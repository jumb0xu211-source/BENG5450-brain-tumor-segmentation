from nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_Xepochs import nnUNetTrainer_250epochs


class nnUNetTrainer_250epochs_save10(nnUNetTrainer_250epochs):
    """nnU-Net with 250 epochs; checkpoint every 10 epochs (default 50) to survive 24 h job limits."""
    def on_train_start(self):
        super().on_train_start()
        self.save_every = 10
