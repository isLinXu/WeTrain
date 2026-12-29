from __future__ import annotations

import pytest

pytest.importorskip("numpy")

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from wetrain.ops.tracking import (
    BaseTracker,
    SwanLabTracker,
    TensorBoardTracker,
    TrackerHub,
    WandBTracker,
)


class TestBaseTracker:
    def test_base_tracker_is_abstract(self):
        with pytest.raises(TypeError):
            BaseTracker()  # type: ignore[abstract]


class TestWandBTracker:
    def test_init_defaults(self):
        tracker = WandBTracker()
        assert tracker.project == "wetrain"
        assert tracker.entity is None
        assert tracker.name is None
        assert tracker.tags == ["wetrain"]
        assert tracker.config == {}
        assert tracker._run is None

    def test_init_with_name(self):
        tracker = WandBTracker(name="my-run")
        assert tracker.name == "my-run"

    def test_ensure_init_lazy(self):
        tracker = WandBTracker(project="test-proj")
        assert tracker._run is None
        mock_run = MagicMock()
        fake_wandb = MagicMock()
        fake_wandb.init.return_value = mock_run
        with patch.dict("sys.modules", {"wandb": fake_wandb}):
            tracker._ensure_init()
            assert tracker._run is mock_run
            fake_wandb.init.assert_called_once_with(
                project="test-proj",
                entity=None,
                name=None,
                tags=["wetrain"],
                config={},
                mode="online",
            )
        # Second call is a no-op because _run is already set
        tracker._ensure_init()
        fake_wandb.init.assert_called_once()

    def test_ensure_init_import_error(self):
        tracker = WandBTracker()
        with patch.dict("sys.modules", {"wandb": None}):
            with pytest.raises(ImportError) as exc_info:
                tracker._ensure_init()
            assert "wandb is not installed" in str(exc_info.value)

    def test_log_backward_compatible(self):
        tracker = WandBTracker()
        mock_run = MagicMock()
        tracker._run = mock_run
        tracker.log({"loss": 0.5}, step=10)
        mock_run.log.assert_called_once_with({"loss": 0.5}, step=10)

    def test_log_scalars_delegates_to_run(self):
        tracker = WandBTracker()
        mock_run = MagicMock()
        tracker._run = mock_run
        tracker.log_scalars({"loss": 0.5}, step=10)
        mock_run.log.assert_called_once_with({"loss": 0.5}, step=10)

    def test_log_image(self):
        tracker = WandBTracker()
        mock_run = MagicMock()
        fake_wandb = MagicMock()
        fake_image_cls = MagicMock()
        fake_wandb.Image = fake_image_cls
        tracker._run = mock_run
        with patch.dict("sys.modules", {"wandb": fake_wandb}):
            tracker.log_image("pred", [1, 2, 3], step=5, caption="test")
        fake_image_cls.assert_called_once_with([1, 2, 3], caption="test")
        mock_run.log.assert_called_once()

    def test_log_table(self):
        tracker = WandBTracker()
        mock_run = MagicMock()
        fake_wandb = MagicMock()
        tracker._run = mock_run
        with patch.dict("sys.modules", {"wandb": fake_wandb}):
            tracker.log_table("samples", ["a", "b"], [[1, 2], [3, 4]], step=2)
        fake_wandb.Table.assert_called_once_with(columns=["a", "b"], data=[[1, 2], [3, 4]])
        mock_run.log.assert_called_once()

    def test_log_histogram(self):
        tracker = WandBTracker()
        mock_run = MagicMock()
        fake_wandb = MagicMock()
        tracker._run = mock_run
        with patch.dict("sys.modules", {"wandb": fake_wandb}):
            tracker.log_histogram("grads", [0.1, 0.2, 0.3], step=1, num_bins=32)
        fake_wandb.Histogram.assert_called_once_with([0.1, 0.2, 0.3], num_bins=32)
        mock_run.log.assert_called_once()

    def test_log_config(self):
        tracker = WandBTracker()
        mock_run = MagicMock()
        tracker._run = mock_run
        tracker.log_config({"lr": 0.001})
        mock_run.config.update.assert_called_once_with({"lr": 0.001})

    def test_finish_closes_run(self):
        tracker = WandBTracker()
        mock_run = MagicMock()
        tracker._run = mock_run
        tracker.finish()
        mock_run.finish.assert_called_once()
        assert tracker._run is None

    def test_finish_when_not_initialized(self):
        tracker = WandBTracker()
        # Should not raise
        tracker.finish()
        assert tracker._run is None


class TestSwanLabTracker:
    def test_init_defaults(self):
        tracker = SwanLabTracker()
        assert tracker.project == "wetrain"
        assert tracker.experiment_name is None
        assert tracker.description is None
        assert tracker.config == {}
        assert tracker.logdir == "swanlog"
        assert tracker.mode == "cloud"
        assert tracker._run is None

    def test_ensure_init_lazy(self):
        tracker = SwanLabTracker(project="test-proj")
        assert tracker._run is None
        fake_swanlab = MagicMock()
        fake_run = MagicMock()
        fake_swanlab.init.return_value = fake_run
        with patch.dict("sys.modules", {"swanlab": fake_swanlab}):
            tracker._ensure_init()
            assert tracker._run is fake_run
            fake_swanlab.init.assert_called_once_with(
                project="test-proj",
                experiment_name=None,
                description=None,
                config={},
                logdir="swanlog",
                mode="cloud",
            )
        # Second call is a no-op
        tracker._ensure_init()
        fake_swanlab.init.assert_called_once()

    def test_ensure_init_import_error(self):
        tracker = SwanLabTracker()
        with patch.dict("sys.modules", {"swanlab": None}):
            with pytest.raises(ImportError) as exc_info:
                tracker._ensure_init()
            assert "swanlab is not installed" in str(exc_info.value)

    def test_log_scalars(self):
        tracker = SwanLabTracker()
        fake_swanlab = MagicMock()
        tracker._run = MagicMock()
        with patch.dict("sys.modules", {"swanlab": fake_swanlab}):
            tracker.log_scalars({"loss": 0.5}, step=10)
        fake_swanlab.log.assert_called_once_with({"loss": 0.5}, step=10)

    def test_log_image(self):
        tracker = SwanLabTracker()
        fake_swanlab = MagicMock()
        fake_image_cls = MagicMock()
        fake_swanlab.Image = fake_image_cls
        tracker._run = MagicMock()
        with patch.dict("sys.modules", {"swanlab": fake_swanlab}):
            tracker.log_image("pred", [1, 2, 3], step=5, caption="test")
        fake_image_cls.assert_called_once_with([1, 2, 3])
        fake_swanlab.log.assert_called_once()

    def test_log_table_degraded_to_text(self):
        tracker = SwanLabTracker()
        fake_swanlab = MagicMock()
        fake_text_cls = MagicMock()
        fake_swanlab.Text = fake_text_cls
        tracker._run = MagicMock()
        with patch.dict("sys.modules", {"swanlab": fake_swanlab}):
            tracker.log_table("samples", ["a", "b"], [[1, 2]], step=2)
        fake_text_cls.assert_called_once()
        fake_swanlab.log.assert_called_once()

    def test_log_histogram_degraded(self):
        tracker = SwanLabTracker()
        fake_swanlab = MagicMock()
        tracker._run = MagicMock()
        with patch.dict("sys.modules", {"swanlab": fake_swanlab}):
            tracker.log_histogram("grads", [0.1, 0.2, 0.3], step=1, num_bins=32)
        fake_swanlab.log.assert_called_once()
        call_args = fake_swanlab.log.call_args
        assert "grads" in call_args[0][0]

    def test_log_config(self):
        tracker = SwanLabTracker()
        fake_swanlab = MagicMock()
        tracker._run = MagicMock()
        with patch.dict("sys.modules", {"swanlab": fake_swanlab}):
            tracker.log_config({"lr": 0.001})
        fake_swanlab.config.update.assert_called_once_with({"lr": 0.001})

    def test_finish(self):
        tracker = SwanLabTracker()
        fake_swanlab = MagicMock()
        tracker._run = MagicMock()
        with patch.dict("sys.modules", {"swanlab": fake_swanlab}):
            tracker.finish()
        fake_swanlab.finish.assert_called_once()
        assert tracker._run is None

    def test_finish_when_not_initialized(self):
        tracker = SwanLabTracker()
        # Should not raise
        tracker.finish()
        assert tracker._run is None


class TestTensorBoardTracker:
    def test_init_defaults(self):
        tracker = TensorBoardTracker()
        assert tracker.log_dir == "runs/wetrain"
        assert tracker._writer is None

    def test_ensure_init_lazy(self):
        tracker = TensorBoardTracker(log_dir="runs/test")
        assert tracker._writer is None
        mock_writer = MagicMock()
        fake_tb = MagicMock()
        fake_tb.SummaryWriter.return_value = mock_writer
        with patch.dict("sys.modules", {"torch.utils.tensorboard": fake_tb}):
            tracker._ensure_init()
            assert tracker._writer is mock_writer
            fake_tb.SummaryWriter.assert_called_once_with(log_dir="runs/test")
        # Second call is a no-op
        tracker._ensure_init()
        fake_tb.SummaryWriter.assert_called_once()

    def test_ensure_init_import_error(self):
        tracker = TensorBoardTracker()
        with patch.dict("sys.modules", {"torch.utils.tensorboard": None}):
            with pytest.raises(ImportError) as exc_info:
                tracker._ensure_init()
            assert "tensorboard is not installed" in str(exc_info.value)

    def test_log_backward_compatible(self):
        tracker = TensorBoardTracker()
        mock_writer = MagicMock()
        tracker._writer = mock_writer
        tracker.log("loss", 0.5, step=10)
        mock_writer.add_scalar.assert_called_once_with("loss", 0.5, 10)

    def test_log_dict_backward_compatible(self):
        tracker = TensorBoardTracker()
        mock_writer = MagicMock()
        tracker._writer = mock_writer
        tracker.log_dict({"loss": 0.5, "acc": 0.9}, step=5)
        assert mock_writer.add_scalar.call_count == 2

    def test_log_scalars(self):
        tracker = TensorBoardTracker()
        mock_writer = MagicMock()
        tracker._writer = mock_writer
        tracker.log_scalars({"loss": 0.5, "acc": 0.9}, step=5)
        assert mock_writer.add_scalar.call_count == 2
        mock_writer.add_scalar.assert_any_call("loss", 0.5, 5)
        mock_writer.add_scalar.assert_any_call("acc", 0.9, 5)

    def test_log_histogram(self):
        tracker = TensorBoardTracker()
        mock_writer = MagicMock()
        tracker._writer = mock_writer
        tracker.log_histogram("grads", np.array([0.1, 0.2, 0.3]), step=1)
        mock_writer.add_histogram.assert_called_once()

    def test_log_image(self):
        tracker = TensorBoardTracker()
        mock_writer = MagicMock()
        tracker._writer = mock_writer
        img = np.zeros((8, 8, 3), dtype=np.uint8)
        tracker.log_image("sample", img, step=2)
        mock_writer.add_image.assert_called_once()

    def test_finish_closes_writer(self):
        tracker = TensorBoardTracker()
        mock_writer = MagicMock()
        tracker._writer = mock_writer
        tracker.finish()
        mock_writer.close.assert_called_once()
        assert tracker._writer is None

    def test_finish_when_not_initialized(self):
        tracker = TensorBoardTracker()
        # Should not raise
        tracker.finish()
        assert tracker._writer is None


class TestTrackerHub:
    def test_add_and_log_dispatch(self):
        hub = TrackerHub()
        wandb_tracker = WandBTracker()
        tb_tracker = TensorBoardTracker()

        wandb_mock_run = MagicMock()
        wandb_tracker._run = wandb_mock_run

        tb_mock_writer = MagicMock()
        tb_tracker._writer = tb_mock_writer

        hub.add(wandb_tracker)
        hub.add(tb_tracker)

        hub.log({"loss": 0.5}, step=10)

        wandb_mock_run.log.assert_called_once_with({"loss": 0.5}, step=10)
        assert tb_mock_writer.add_scalar.call_count == 1
        tb_mock_writer.add_scalar.assert_called_once_with("loss", 0.5, 10)

    def test_log_scalars_dispatch(self):
        hub = TrackerHub()
        wandb_tracker = WandBTracker()
        tb_tracker = TensorBoardTracker()

        wandb_mock_run = MagicMock()
        wandb_tracker._run = wandb_mock_run

        tb_mock_writer = MagicMock()
        tb_tracker._writer = tb_mock_writer

        hub.add(wandb_tracker)
        hub.add(tb_tracker)

        hub.log_scalars({"loss": 0.5}, step=10)

        wandb_mock_run.log.assert_called_once_with({"loss": 0.5}, step=10)
        tb_mock_writer.add_scalar.assert_called_once_with("loss", 0.5, 10)

    def test_log_image_gracefully_skips_unsupported(self):
        hub = TrackerHub()
        # TensorBoard supports images, wandb also supports
        tb_tracker = TensorBoardTracker()
        tb_mock_writer = MagicMock()
        tb_tracker._writer = tb_mock_writer
        hub.add(tb_tracker)

        img = np.zeros((8, 8, 3), dtype=np.uint8)
        hub.log_image("sample", img, step=2)
        tb_mock_writer.add_image.assert_called_once()

    def test_log_config_dispatch(self):
        hub = TrackerHub()
        wandb_tracker = WandBTracker()
        wandb_mock_run = MagicMock()
        wandb_tracker._run = wandb_mock_run
        hub.add(wandb_tracker)

        hub.log_config({"lr": 0.001})
        wandb_mock_run.config.update.assert_called_once_with({"lr": 0.001})

    def test_finish_all_trackers(self):
        hub = TrackerHub()
        wandb_tracker = WandBTracker()
        tb_tracker = TensorBoardTracker()

        wandb_mock_run = MagicMock()
        wandb_tracker._run = wandb_mock_run

        tb_mock_writer = MagicMock()
        tb_tracker._writer = tb_mock_writer

        hub.add(wandb_tracker)
        hub.add(tb_tracker)
        hub.finish()

        wandb_mock_run.finish.assert_called_once()
        tb_mock_writer.close.assert_called_once()
        assert wandb_tracker._run is None
        assert tb_tracker._writer is None

    def test_empty_hub_log_and_finish_noop(self):
        hub = TrackerHub()
        # Should not raise
        hub.log({"loss": 0.5})
        hub.finish()
