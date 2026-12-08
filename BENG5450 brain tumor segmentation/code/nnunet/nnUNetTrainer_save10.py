from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class nnUNetTrainer_save10(nnUNetTrainer):
    """Standard nnU-Net (1000 epochs). Only change: save checkpoint every 10 epochs (default 50),
    so less training is lost when a 24-hour cluster job hits its time limit."""
    def on_train_start(self):
        super().on_train_start()
        self.save_every = 10
