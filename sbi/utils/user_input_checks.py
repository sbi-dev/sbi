# This file is part of sbi, a toolkit for simulation-based inference. sbi is licensed
# under the Apache License Version 2.0, see <https://www.apache.org/licenses/>

import warnings
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Optional,
    Sequence,
    Tuple,
    Union,
    cast,
)

import torch
from numpy import ndarray
from torch import Tensor, float32, nn
from torch.distributions import Distribution, Independent, Uniform

from sbi.sbi_types import Array, CustomPrior
from sbi.utils.nn_utils import probe_module
from sbi.utils.prior_support import validate_prior_support
from sbi.utils.sbiutils import within_support
from sbi.utils.torchutils import (
    BoxUniform,
    atleast_2d,
    canonical_device,
)
from sbi.utils.user_input_checks_utils import (
    CustomPriorWrapper,
    MultipleIndependent,
    OneDimPriorWrapper,
    convert_distribution_to_float32,
)

if TYPE_CHECKING:
    from sbi.neural_nets.net_builders.estimator_configs import (
        _PerModelConfigBase,
    )


def check_prior(prior: Any) -> None:
    """Check that prior is a PyTorch distribution with a usable support.

    Raises:
        AssertionError: If the prior is not a PyTorch distribution (or None).
        ValueError: If sbi cannot decide which parameters the prior allows, see
            `validate_prior_support()`.
    """

    if prior is None:
        pass
    else:
        assert isinstance(
            prior, Distribution
        ), """Prior must be a PyTorch Distribution. Use
        `sbi.utils.user_input_checks.process_prior` for wrapping custom priors and
        lists of independent priors."""
        validate_prior_support(prior)


def _prior_parameter_shape(prior: Distribution) -> torch.Size:
    """Return the shape of one parameter set of the prior, without batch dimension."""
    shape = prior.batch_shape + prior.event_shape
    if shape:
        return shape
    # Custom distributions may not declare their shapes, so a sample decides. It
    # must not advance the user's random state.
    with torch.random.fork_rng(devices=[]):
        return prior.sample().shape


def reject_scalar_prior(prior: Optional[Distribution]) -> None:
    """Raise if the prior is a scalar distribution, e.g. `Normal(0.0, 1.0)`.

    Its log prob has shape (N, 1) for parameters of shape (N, 1). Added to a log
    likelihood of shape (N,), it would broadcast to (N, N).

    Raises:
        ValueError: If the prior declares no batch or event shape and its samples
            are scalars.
    """
    if isinstance(prior, Distribution) and _prior_parameter_shape(prior) == ():
        raise ValueError(
            "The prior is a scalar distribution. Give its parameters a length-one "
            "axis, e.g. `Normal(zeros(1), ones(1))`."
        )


def maybe_wrap_batched_1d_prior(
    prior: Optional[Distribution],
) -> Optional[Distribution]:
    """Return the prior such that its log prob has one value per sample.

    A 1-D prior with batch shape (1,), e.g. `Normal(zeros(1), ones(1))`, returns log
    probs of shape (N, 1). Added to a log likelihood of shape (N,), they would
    broadcast to (N, N). `Independent` makes the batch dimension an event dimension
    and keeps the base distribution visible to code that chooses a formula by type.

    Args:
        prior: Prior distribution, or None.

    Returns:
        `Independent(prior, 1)` if the prior has batch shape (1,) and no event shape,
        else the prior unchanged.
    """
    # `OneDimPriorWrapper` declares batch shape (1,) but returns one value per sample.
    # A prior with an event shape already returns one value per row of flat (N, D)
    # parameters; `Independent` would sum over the rows.
    if (
        isinstance(prior, Distribution)
        and not isinstance(prior, OneDimPriorWrapper)
        and prior.batch_shape == torch.Size([1])
        and prior.event_shape == torch.Size([])
    ):
        return Independent(prior, 1)
    return prior


def process_prior(
    prior: Union[Sequence[Distribution], Distribution, CustomPrior],
    custom_prior_wrapper_kwargs: Optional[Dict] = None,
) -> Tuple[Distribution, int, bool]:
    """
    Return PyTorch distribution-like prior from user-provided prior.

    NOTE: If the prior argument is a sequence of PyTorch distributions, \
    they will be interpreted as independent prior dimensions wrapped in a \
    :class:`MultipleIndependent` PyTorch Distribution. In case the elements \
    are not PyTorch distributions, make sure to use :func:`process_prior` \
    on each element in the list beforehand.

    NOTE: Returns a tuple `(processed_prior, num_params, \
        whether_prior_returns_numpy)`. The last two entries in the tuple\
        can be passed on to `process_simulator` to prepare the simulator. For \
        example, it ensures parameters are cast to numpy or adds a batch \
        dimension to the simulator output, if needed.

    Args:
        prior (:class:`~torch.distributions.distribution.Distribution` \
            or Sequence[:class:`~torch.distributions.distribution.Distribution`]):
            Prior object with `.sample()` and `.log_prob()`, or a sequence \
                of such objects.
        custom_prior_wrapper_kwargs (dict, optional):
            Additional arguments passed to the wrapper class that processes the prior
            into a PyTorch Distribution, such as bounds (`lower_bound`, `upper_bound`)
            or argument constraints (`arg_constraints`).

    Raises:
        AttributeError: If prior objects lack `.sample()` or `.log_prob()`.

    Returns:
        Tuple[torch.distributions.Distribution, int, bool]:
            - `prior`: A PyTorch-compatible prior.
            - `theta_numel`: Dimensionality of a single sample from the prior.
            - `prior_returns_numpy`: Whether the prior originally returned NumPy arrays.

    Example
    --------

    ::

        import torch
        from torch.distributions import Uniform
        from sbi.utils.user_input_checks import process_prior

        prior = Uniform(torch.zeros(1), torch.ones(1))
        prior, theta_numel, prior_returns_numpy = process_prior(prior)
    """

    # If prior is a sequence, assume independent components and check as PyTorch prior.
    if isinstance(prior, Sequence):
        warnings.warn(
            f"Prior was provided as a sequence of {len(prior)} priors. They will be "
            "interpreted as independent of each other and matched in order to the "
            "components of the parameter.",
            stacklevel=2,
        )
        # process individual priors
        prior = [process_prior(p, custom_prior_wrapper_kwargs)[0] for p in prior]
        return process_pytorch_prior(MultipleIndependent(prior))

    if isinstance(prior, Distribution):
        return process_pytorch_prior(prior)

    # Otherwise it is a custom prior - check for `.sample()` and `.log_prob()`.
    else:
        return process_custom_prior(prior, custom_prior_wrapper_kwargs)


def process_custom_prior(
    prior, custom_prior_wrapper_kwargs: Optional[Dict] = None
) -> Tuple[Distribution, int, bool]:
    """Check and return corrected prior object defined by the user.

    Args:
        prior: Prior object with `.sample()` and `.log_prob()` as provided by the user.
        custom_prior_wrapper_kwargs: kwargs to be passed to the class that wraps a
            custom prior into a pytorch Distribution, e.g., for passing bounds for a
            prior with bounded support (lower_bound, upper_bound), or argument
            constraints.
            (arg_constraints), see pytorch.distributions.Distribution for more info.

    Returns:
        prior: sbi-compatible prior.
        theta_numel: Number of parameters - elements in a single sample from the prior.
        is_prior_numpy: Whether the prior returned Numpy arrays before wrapping.
    """

    check_prior_attributes(prior)
    check_prior_batch_behavior(prior)
    prior, is_prior_numpy = maybe_wrap_prior_as_pytorch(
        prior, custom_prior_wrapper_kwargs
    )
    check_prior_return_type(prior)
    validate_prior_support(prior)
    theta_numel = prior.sample().numel()

    return prior, theta_numel, is_prior_numpy


def maybe_wrap_prior_as_pytorch(
    prior, custom_prior_wrapper_kwargs: Optional[Dict[str, Any]] = None
) -> Tuple[Distribution, bool]:
    """Check prior return type and maybe wrap as PyTorch.

    Args:
        prior: Prior object with `.sample()` and `.log_prob()` as provided by the user.
        custom_prior_wrapper_kwargs: kwargs to be passed to the class that wraps a
            custom prior into a pytorch Distribution, e.g., for passing bounds for a
            prior with bounded support (lower_bound, upper_bound), or argument
            constraints.
            (arg_constraints), see pytorch.distributions.Distribution for more info.

    Raises:
        TypeError: If `.sample()` and `.log_prob()` do not both return PyTorch
            Tensors, or both return Numpy arrays.

    Returns:
        prior: Prior that emits samples and evaluates log prob as PyTorch Tensors.
        is_prior_numpy: Whether the prior returned Numpy arrays before wrapping.
    """

    theta = prior.sample((1,))
    log_probs = prior.log_prob(theta)

    # Check return types
    if isinstance(theta, Tensor) and isinstance(log_probs, Tensor):
        # XXX: We wrap to get a Distribution. But this might interfere with the fact
        # that the custom prior can be a probabilistic program.
        prior = CustomPriorWrapper(
            custom_prior=prior,
            event_shape=torch.Size([theta.numel()]),
            **custom_prior_wrapper_kwargs or {},
        )
        is_prior_numpy = False
    elif isinstance(theta, ndarray) and isinstance(log_probs, ndarray):
        # infer event shape from single numpy sample.
        event_shape = torch.Size([theta.size])
        prior = CustomPriorWrapper(
            custom_prior=prior,
            event_shape=event_shape,
            **custom_prior_wrapper_kwargs or {},
        )
        is_prior_numpy = True
    else:
        raise TypeError(
            f"Prior must return torch.Tensor or ndarray, but returns {type(theta)}"
        )
    return cast(Distribution, prior), is_prior_numpy


def process_pytorch_prior(prior: Distribution) -> Tuple[Distribution, int, bool]:
    """Return PyTorch prior adapted to the requirements for sbi.

    Args:
        prior: PyTorch distribution prior provided by the user.

    Raises:
        ValueError: If prior is defined over an unwrapped scalar variable.

    Returns:
        prior: PyTorch distribution prior.
        theta_numel: Number of parameters - elements in a single sample from the prior.
        prior_returns_numpy: False.
    """

    # Before the checks below sample and evaluate the prior: they would fail with
    # PyTorch's error for a prior that sbi rejects for a reason it can name.
    validate_prior_support(prior)

    # Reject unwrapped scalar priors.
    # This will reject Uniform priors with dimension larger than 1.
    if prior.sample().ndim == 0:
        raise ValueError(
            "Detected scalar prior. Please make sure to pass a PyTorch prior with "
            "`batch_shape=torch.Size([1])` or `event_shape=torch.Size([1])`."
        )
    # Cast 1D Uniform to BoxUniform to avoid shape error in mdn log prob.
    elif isinstance(prior, Uniform) and prior.batch_shape.numel() == 1:
        prior = BoxUniform(low=prior.low, high=prior.high)
        warnings.warn(
            "Casting 1D Uniform prior to BoxUniform to match sbi batch requirements.",
            stacklevel=2,
        )

    check_prior_batch_behavior(prior)
    check_prior_batch_dims(prior)

    prior_dtype = prior.sample().dtype
    if prior_dtype != float32:
        warnings.warn(
            f"Prior has dtype {prior_dtype}. sbi rebuilds the prior in float32 or, "
            "if that fails, casts its samples and log probs to float32.",
            stacklevel=2,
        )
        prior = convert_distribution_to_float32(prior)

    check_prior_return_type(prior)

    # Potentially required wrapper if the prior returns an additional sample dimension
    # for `.log_prob()`. Prefer `Independent`: the vector field methods recognise it
    # and use exact formulas for it.
    if prior.log_prob(_sample_within_support(prior, 10)).shape == torch.Size([10, 1]):
        if prior.batch_shape == torch.Size([1]):
            prior = Independent(prior, 1, validate_args=False)
        else:
            prior = OneDimPriorWrapper(prior)

    theta_numel = prior.sample().numel()

    return prior, theta_numel, False


def check_prior_batch_dims(prior) -> None:
    """Check if batch shape of the prior is smaller or equal to 1.

    Raises:
        ValueError: If `batch_shape` larger than 1.
    """

    if prior.batch_shape.numel() > 1:
        raise ValueError(
            """The specified prior has `batch_shape` larger than 1. Please
            specify a prior with batch_shape smaller equal to 1 and `event_shape`
            equal to number of parameters of your model.

            In case your intention was to pass a univariate distribution like Uniform
            (or Beta, Gamma, etc.) defined over multiple parameters, consider instead
            using `torch.distributions.Independent` to reinterpret batch dimensions as
            event dimensions, or use the `MultipleIndependent` distribution we provide.

            To use `sbi.utils.MultipleIndependent`, just pass a list of priors, e.g. to
            specify a uniform prior over two parameters, pass as prior:
                prior = [
                            Uniform(torch.zeros(1), torch.ones(1)),
                            Uniform(torch.ones(1), 2 * torch.ones(1))
                        ]
            or, to pass a Gamma over the first parameter and a correlated Gaussian over
            the other two, write:
                prior = [
                            Gamma(torch.ones(1), 2 * torch.ones(1)),
                            MVG(torch.zeros(2), tensor([[1., 0.1], [0.1, 2.]])),
                        ]
            """
        )


def check_for_possibly_batched_x_shape(x_shape):
    """Raise `ValueError` if dimensionality of simulations doesn't match requirements.

    sbi does not support multiple observations yet. For 2D observed data the leading
    dimension will be interpreted as batch dimension and a `ValueError` is raised if the
    batch dimension is larger than 1.

    Multidimensional observations e.g., images, are allowed when they are passed with an
    additional leading batch dimension of size 1.
    """

    x_ndim = len(x_shape)
    inferred_batch_shape, *inferred_data_shape = x_shape

    # Reject multidimensional data with batch_shape > 1.
    if x_ndim > 1 and inferred_batch_shape > 1:
        raise ValueError(
            """The `x` passed to condition the posterior for evaluation or sampling
                has an inferred batch shape larger than one. This is not supported in
                some sbi methods for reasons depending on the scenario:

                    - in case you want to evaluate or sample conditioned on several iid
                      xs e.g., (p(theta | [x1, x2, x3])), this is fully supported only
                      for likelihood based SNLE and SNRE. For SNPE it is supported only
                      for a fixed number of trials and using an appropriate embedding
                      net, i.e., by treating the trials as additional data dimension. In
                      that case, make sure to pass xo with a leading batch dimensionen.

                    - in case you trained with a single round to do amortized inference
                    and now you want to evaluate or sample a given theta conditioned on
                    several xs, one after the other, e.g, p(theta | x1), p(theta | x2),
                    p(theta| x3): this broadcasting across xs is not supported in sbi.
                    Instead, what you can do it to call posterior.log_prob(theta, xi)
                    multiple times with different xi.

                    - finally, if your observation is multidimensional, e.g., an image,
                    make sure to pass it with a leading batch dimension, e.g., with
                    shape (1, xdim1, xdim2). Beware that the current implementation
                    of sbi might not provide stable support for this and result in
                    shape mismatches.

            NOTE: below we use list notation to reduce clutter, but `x` should be of
            type torch.Tensor or ndarray.

            For example:

            > x_o = [[1]]
            > x_o = [[1, 2, 3]]

            are interpreted as single observations with a leading batch dimension of
            one. However

            > x_o = [ [1], [2] ]
            > x_o = [ [1,2,3], [4,5,6] ]

            are interpreted as a batch of two scalar or vector observations, which
            is not supported yet. The following is interpreted as a matrix-shaped
            observation, e.g. a monochromatic image:

            > x_o = [ [[1,2,3], [4,5,6]] ]

            Finally, for convenience,

            > x_o = [1]
            > x_o = [1, 2, 3]

            will be interpreted as a single scalar or single vector observation
            respectively, without the user needing to wrap or unsqueeze them.
            """
        )
    else:
        pass


def check_prior_attributes(prior) -> None:
    """Check for prior methods sample(sample_shape) .log_prob(value) methods.

    Raises:
        AttributeError: if either of the two methods doesn't exist.
    """

    # Sample a batch of two parameters to check batch behaviour > 1 and that
    # `.sample()` can handle a tuple argument.
    num_samples = 2
    try:
        theta = prior.sample((num_samples,))
    except AttributeError as err:
        raise AttributeError(
            "Prior needs method `.sample()`. Consider using a PyTorch distribution."
        ) from err
    except TypeError as err:
        raise TypeError(
            f"""The `prior.sample()` method must accept Tuple arguments, e.g.,
            prior.sample(({num_samples}, )) to sample a batch of 2 parameters. Consider
            using a PyTorch distribution."""
        ) from err
    except Exception as err:  # Catch any other error.
        raise ValueError(
            f"""Something went wrong when sampling a batch of parameters
            from the prior as `prior.sample(({num_samples}, ))`. Consider using a
            PyTorch distribution."""
        ) from err
    try:
        prior.log_prob(theta)
    except AttributeError as err:
        raise AttributeError(
            "Prior needs method `.log_prob()`. Consider using a PyTorch distribution."
        ) from err
    except Exception as err:  # Catch any other error.
        raise ValueError(
            """Something went wrong when evaluating a batch of parameters theta
            with `prior.log_prob(theta)`. Consider using a PyTorch distribution."""
        ) from err


def check_prior_return_type(
    prior, return_type: Optional[torch.dtype] = float32
) -> None:
    """Check whether prior.sample() returns float32 Tensor."""

    prior_dtype = prior.sample().dtype
    assert prior_dtype == return_type, (
        f"Prior return type must be {return_type}, but is {prior_dtype}."
    )


def check_prior_batch_behavior(prior) -> None:
    """Assert that it is possible to sample and evaluate batches of parameters."""

    # Check for correct batch size in .sample and .log_prob
    num_samples = 1
    theta = _sample_within_support(prior, num_samples)
    log_probs = prior.log_prob(theta)

    assert (
        len(theta.shape) >= 2
    ), f"""A parameter batch sampled from the prior must be at least 2D,
    (num_samples, parameter_dim), but is {len(theta.shape)}"""

    num_sampled, *parameter_dim = theta.shape
    # Using len here because `log_prob` could be `ndarray` or `torch.Tensor`.
    num_log_probs = len(log_probs)

    assert num_sampled == num_samples, (
        "prior.sample((batch_size, )) must return batch_size parameters."
    )

    assert num_log_probs == num_samples, (
        "prior.log_prob must return as many log probs as samples."
    )


def _sample_within_support(prior, num_samples: int, max_num_tries: int = 10):
    """Return prior samples to evaluate the prior at.

    Samples of a valid prior can round onto the boundary of its support, where a
    PyTorch distribution with argument validation raises.
    """
    theta = prior.sample((num_samples,))
    if not isinstance(prior, Distribution):
        return theta
    for _ in range(max_num_tries):
        if within_support(prior, theta).all():
            break
        theta = prior.sample((num_samples,))
    return theta


def check_prior_support(prior):
    """Check whether prior allows to check for support.

    This either uses the PyTorch support property, or the custom prior .logprob method
    """

    try:
        within_support(prior, prior.sample((1,)))
    except NotImplementedError as err:
        raise NotImplementedError(
            """The prior must implement the support property or allow to call
            .log_prob() outside of support."""
        ) from err


def check_data_device(datum_1: torch.Tensor, datum_2: torch.Tensor) -> None:
    """Checks if two tensors have the seme device. Fails if there is a device
    discrepancy

    Args:
        datum_1: torch `Tensor`
        datum_2: torch `Tensor`
    """
    assert datum_1.device == datum_2.device, (
        "Mismatch in fed data's device: "
        f"datum_1 has device '{datum_1.device}' whereas "
        f"datum_2 has device '{datum_2.device}'. Please "
        "use data from a common device."
    )


def process_simulator(
    user_simulator: Callable,
    prior: Distribution,
    is_numpy_simulator: bool,
) -> Callable:
    """Returns a simulator that meets the requirements for usage in sbi.

    Args:
        user_simulator (Callable):
            simulator provided by the user, possibly written in numpy.
        prior (torch.distributions.Distribution):
            prior as pytorch distribution or processed with :func:`process_prior`.
        is_numpy_simulator (bool):
            whether the simulator needs theta in numpy types, returned
            from `process_prior`.

    Returns:
        Callable:
            simulator: processed simulator that returns :class:`torch.Tensor` \
                and can handle batches of parameters.

    Example
    --------

    ::

        import torch
        from sbi.utils.user_input_checks import process_simulator
        from torch.distributions import Uniform
        from sbi.utils.user_input_checks import process_prior

        prior = Uniform(torch.zeros(1), torch.ones(1))
        prior, theta_numel, prior_returns_numpy = process_prior(prior)
        simulator = lambda theta: theta + 1
        simulator = process_simulator(simulator, prior, prior_returns_numpy)
    """

    assert isinstance(user_simulator, Callable), "Simulator must be a function."

    joblib_simulator = wrap_as_joblib_efficient_simulator(
        user_simulator, is_numpy_simulator
    )

    batch_simulator = ensure_batched_simulator(joblib_simulator, prior)

    return batch_simulator


# New simulator wrapper, deriving from #1175 refactoring of simulate_for_sbi.
# It casts the simulator output to a tensor, and the input to numpy for a numpy
# prior. This is not efficient (~3 times slowdown), but is compatible with the new
# joblib. It should be removed with a future restructuring of the simulation pipeline.
def wrap_as_joblib_efficient_simulator(
    simulator: Callable, is_numpy_simulator: bool
) -> Callable:
    """Return a simulator that accepts `ndarray` or `Tensor` and returns a `Tensor`.

    Args:
        simulator: User simulator.
        is_numpy_simulator: Whether to pass the simulator `theta` as a numpy array
            instead of a `Tensor`.

    Returns:
        Simulator that returns float32 tensors.
    """

    def joblib_simulator(theta: Union[ndarray, Tensor]) -> Tensor:
        if not is_numpy_simulator:
            theta = torch.as_tensor(theta)
        elif isinstance(theta, Tensor):
            theta = theta.detach().cpu().numpy()
        x = simulator(theta)
        if isinstance(x, ndarray) and any(stride < 0 for stride in x.strides):
            x = x.copy()  # Torch cannot read negative strides.
        x = torch.as_tensor(x)
        if x.is_complex():
            raise TypeError(
                "The simulator returns complex values, but sbi needs real ones. "
                "Return, for example, the real and imaginary parts as features."
            )
        return x.to(float32, copy=True)  # The simulator may reuse x.

    return joblib_simulator


def ensure_batched_simulator(simulator: Callable, prior) -> Callable:
    """Return a simulator with batched output.

    Return the unchanged simulator if it can already simulate multiple parameter
    vectors per call. Otherwise, wrap as simulator with batched output (leading batch
    dimension of shape [1]).
    """

    is_batched_simulator = True
    try:
        # Probe two distinct batch sizes (both > 1): a non-batched simulator whose
        # output leading dim coincidentally matches one size cannot match both (#1878).
        for batch_size in (2, 3):
            output_shape = simulator(prior.sample((batch_size,))).shape
            assert len(output_shape) > 1
            assert output_shape[0] == batch_size
    except Exception:
        is_batched_simulator = False

    return simulator if is_batched_simulator else get_batch_loop_simulator(simulator)


def get_batch_loop_simulator(simulator: Callable) -> Callable:
    """Return simulator wrapped with `map` to handle batches of parameters.

    Note: this batches the simulator only syntactically, there are no performance
    benefits as with true vectorization."""

    def batch_loop_simulator(theta: Tensor) -> Tensor:
        """Return a batch of simulations by looping over a batch of parameters."""
        assert theta.ndim > 1, "Theta must have a batch dimension."
        # Simulate in loop
        xs = list(map(simulator, theta))
        # Stack over batch to keep x_shape
        return torch.stack(xs)

    return batch_loop_simulator


def process_x(x: Array, x_event_shape: Optional[torch.Size] = None) -> Tensor:
    """Return observed data adapted to match sbi's shape and type requirements.

    This means that `x` is returned with a `batch_dim`. With `x_event_shape`, an `x`
    of exactly that shape is one observation and gets a batch dimension of 1, and any
    other shape than `(num_observations, *x_event_shape)` raises a ValueError. If
    `x_event_shape` is `None`, the shape is not checked.

    Args:
        x: Observed data as provided by the user.
        x_event_shape: Shape of one observation, without batch dimension.

    Returns:
        x: Observed data of shape `(num_observations, *x_event_shape)`.

    Raises:
        ValueError: If `x` does not match `x_event_shape` or holds no observation.
    """
    input_shape = tuple(torch.as_tensor(x).shape)
    x = atleast_2d(torch.as_tensor(x, dtype=float32))
    if x_event_shape is not None:
        if len(x.shape) == len(x_event_shape):
            x = x.unsqueeze(0)
        if x.shape[1:] != x_event_shape:
            event = tuple(x_event_shape)
            raise ValueError(
                f"x has shape {input_shape}, but one observation has shape {event}. "
                f"Pass one observation of shape {event}, or several of shape "
                f"(num_observations, {', '.join(str(d) for d in event)})."
            )
    if x.shape[0] == 0:
        raise ValueError(
            f"x must hold at least one observation, but its batch dimension is "
            f"empty: {input_shape}."
        )
    return x


def check_sbi_inputs(simulator: Callable, prior: Distribution) -> None:
    """Assert requirements for simulator and prior for usage in sbi.

    Args:
        simulator: simulator function
        prior: prior (Distribution like)
    """
    check_prior_support(prior)
    num_prior_samples = 1
    theta = prior.sample(torch.Size((num_prior_samples,)))
    theta_batch_shape, *_ = theta.shape
    simulation = simulator(theta)
    sim_batch_shape, *sim_event_shape = simulation.shape

    assert isinstance(theta, Tensor), "Parameters theta must be a `Tensor`."
    assert isinstance(simulation, Tensor), "Simulator output must be a `Tensor`."

    assert (
        theta_batch_shape == num_prior_samples
    ), f"""Theta batch shape {theta_batch_shape} must match
        num_samples={num_prior_samples}."""
    assert (
        sim_batch_shape == num_prior_samples
    ), f"""Simulation batch shape {sim_batch_shape} must match
        num_samples={num_prior_samples}."""


def check_estimator_arg(
    estimator: Union[str, Callable, "_PerModelConfigBase"],
) -> None:
    """Check (density or ratio) estimator argument passed by the user.

    Accepts a string identifier, an estimator config, or a build function
    returning an ``nn.Module``.

    Args:
        estimator: The estimator argument to check.
    """
    from sbi.neural_nets.net_builders.estimator_configs import _PerModelConfigBase

    if isinstance(estimator, type) and issubclass(estimator, _PerModelConfigBase):
        raise TypeError(
            f"Got the config class {estimator.__name__}, not an instance. "
            f"Use {estimator.__name__}()."
        )

    if not (
        isinstance(estimator, (str, _PerModelConfigBase))
        or (isinstance(estimator, Callable) and not isinstance(estimator, nn.Module))
    ):
        raise TypeError(
            "The passed density estimator / classifier must be a string, "
            "an estimator config (e.g. NSFConfig), or a "
            f"function returning a nn.Module, but is {type(estimator)}"
        )


def _validate_tensor_properties_and_device(
    tensor: Any,
    name: str,
    data_device: str,
    training_device: str,
    expected_dtype: torch.dtype,
) -> Tensor:
    """Helper to validate a single tensor's type and dtype,
    and move it to the data_device."""
    if not isinstance(tensor, Tensor):
        raise TypeError(f"{name} must be a `torch.Tensor`, but got {type(tensor)}.")

    if tensor.dtype != expected_dtype:
        raise TypeError(
            f"Type of {name} must be {expected_dtype}, but got {tensor.dtype}."
        )

    if canonical_device(tensor.device) != canonical_device(data_device):
        warnings.warn(
            f"{name} has device '{tensor.device}'. "
            f"Moving {name} to the data_device '{data_device}'. "
            f"Training will proceed on device '{training_device}'.",
            stacklevel=3,
        )
        tensor = tensor.to(data_device)
    return tensor


def validate_theta_and_x(
    theta: Any,
    x: Any,
    data_device: str = "cpu",
    training_device: str = "cpu",
    prior: Optional[Distribution] = None,
) -> Tuple[Tensor, Tensor]:
    r"""
    Checks if the passed $(\theta, x)$ are valid.

    Specifically, we check:
    1) If they are (torch) tensors.
    2) If they have the same batchsize.
    3) If they are of `dtype=float32`.

    A one-dimensional theta or x, passed as shape `(num_simulations,)`, gets a
    column: `(num_simulations, 1)`. A zero-dimensional theta or x is one simulation:
    `(1, 1)`. theta and x are handled independently.

    Additionally, We move the data to the specified `data_device`. This is where the
    data is stored and can be separate from `training_device`, where the
    computations for training are performed.

    Raises:
        TypeError: If theta or x is not a float32 `torch.Tensor`.
        ValueError: If theta and x have different numbers of rows, or if one row of
            theta does not hold one value per parameter of the prior.

    Args:
        theta: Parameters.
        x: Simulation outputs.
        data_device: Device where data is stored.
        training_device: Training device for net.
        prior: Prior to check the number of parameters per row of theta against.
            If None, the number is not checked.
    """
    theta = _validate_tensor_properties_and_device(
        theta, "theta", data_device, training_device, torch.float32
    )
    x = _validate_tensor_properties_and_device(
        x, "x", data_device, training_device, torch.float32
    )

    # A zero-dimensional tensor is one simulation of one parameter or feature.
    if theta.ndim == 0:
        theta = theta.reshape(1)
    if x.ndim == 0:
        x = x.reshape(1)

    if theta.shape[0] != x.shape[0]:
        raise ValueError(
            f"Number of parameter sets (={theta.shape[0]}) must match the number of "
            f"simulation outputs (={x.shape[0]})."
        )

    if theta.ndim == 1:
        theta = theta.unsqueeze(-1)
    if x.ndim == 1:
        x = x.unsqueeze(-1)

    if isinstance(prior, Distribution):
        num_parameters = _prior_parameter_shape(prior).numel()
        num_values = theta.shape[1:].numel()
        if num_values != num_parameters:
            raise ValueError(
                f"Each simulation in theta holds {num_values} value(s), but the prior "
                f"has {num_parameters} parameter(s). Pass theta of shape "
                f"(num_simulations, {num_parameters})."
            )

    return theta, x


def validate_inputs(
    inputs: Any,
    data_device: str = "cpu",
    training_device: str = "cpu",
) -> Tensor:
    r"""Check the inputs of a masked (Simformer-style) trainer and move them to
    `data_device`.

    Checks that `inputs` is a float32 tensor of shape `(batch_size, num_variables)`
    or `(batch_size, num_variables, num_features)`.

    Args:
        inputs: Joint inputs of all variables (latent and observed).
        data_device: Device where data is stored.
        training_device: Training device for neural network computations.

    Returns:
        The validated inputs on `data_device`.

    Raises:
        TypeError: If `inputs` is not a float32 `torch.Tensor`.
        ValueError: If `inputs` does not have 2 or 3 dimensions.
    """
    inputs = _validate_tensor_properties_and_device(
        inputs, "inputs", data_device, training_device, torch.float32
    )
    if inputs.dim() not in (2, 3):
        raise ValueError(
            "inputs must have shape (batch_size, num_variables) or "
            "(batch_size, num_variables, num_features), but got shape "
            f"{tuple(inputs.shape)}."
        )
    return inputs


def test_posterior_net_for_multi_d_x(net, theta: Tensor, x: Tensor) -> None:
    """Test log prob method of the net.

    This is done to make sure the net can handle multidimensional inputs via an
    embedding net. If not, it usually fails with a RuntimeError. Here we catch the
    error, append a debug hint and raise it again.

    Args:
        net: A `DensityEstimator`.
    """
    try:
        # torch.nn.functional needs at least two inputs here.
        if hasattr(net, "log_prob"):
            # This only is checked for density estimators, not for classifiers and
            # others
            probe_module(net, theta[:, :2], x[:2], method="log_prob")

    except RuntimeError as rte:
        ndims = x.ndim
        if ndims > 2:
            hint = f"""Debug hint: The simulated data x has {ndims - 1} dimensions.
            With default settings, sbi cannot deal with multidimensional simulations.
            Make sure to use an embedding net that reduces the dimensionality, e.g., a
            CNN in case of images, or change the simulator to return one-dimensional x.
            """
        else:
            hint = "Error while testing posterior net with x/theta shapes."

        raise RuntimeError(f"{hint}\nOriginal error: {rte}") from rte
