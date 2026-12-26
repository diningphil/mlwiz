"""Engine callback implementations for data fetching and the forward pass.

Provides :class:`~mlwiz.training.callback.engine_callback.EngineCallback` and iterable-dataset variants.
"""

from mlwiz.training.event.handler import EventHandler
from mlwiz.training.event.state import State


class EngineCallback(EventHandler):
    r"""
    Class responsible for fetching data and running the forward pass.
    """

    # Allows to profile data loading
    def on_fetch_data(self, state: State):
        """
        Fetches next batch of data from loader and updates the `batch_input`
        field of the state

        Args:
            state (:class:`~training.event.state.State`): object holding
                training information
        """
        data = next(state.loader_iterable)
        state.update(batch_input=data)

    def on_forward(self, state: State):
        """
        Calls the forward method of the model and stores the outputs in the
        `batch_outputs` field of the state.

        Args:
            state (:class:`~training.event.state.State`):
                object holding training information
        """
        # Forward pass
        # state.batch_input holds the input
        outputs = state.model.forward(state.batch_input)
        state.update(batch_outputs=outputs)


class IterableEngineCallback(EngineCallback):
    r"""
    Class that extends :class:`mlwiz.training.callback.EngineCallback`
    to the processing of Iterable-style datasets.
    Needs to be used together with the appropriate engine class
    (DataStreamTrainingEngine).
    """

    def on_fetch_data(self, state: State):
        """
        Fetches next batch of data from loader (if any, as data comes
        from a stream of unknown length)
        and updates the `batch_input` field of the state

        Args:
            state (:class:`~training.event.state.State`):
                object holding training information
        """
        try:
            data = next(state.loader_iterable)
            state.update(batch_input=data)
        except StopIteration:
            state.update(stop_fetching=True)
            state.update(batch_input=None)
