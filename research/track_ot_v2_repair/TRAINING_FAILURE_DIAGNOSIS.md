# Training failure diagnosis

Diagnose the weak standalone compact score before attributing the loss to spatial processing. The parent’s near-chance window AUC is measured before fusion, spatial adjustment or referral selection. Its training logs were not retained per epoch in the released aggregate. The repair records classwise loss, logit dispersion, ranking, averaged scores, optimizer updates and gradient norms per fold and seed.

The first RTX attempt exposed an implementation constraint in PyTorch’s deterministic mode. The historical adaptive-pool CUDA backward kernel raised an error after both compact controls ran. The corrected trial computes the same 16 averaging bins from integer floor and ceiling boundaries with deterministic reductions. CPU forward and backward parity passed for divisible and nondivisible lengths. The failed launch preceded the final selection and accessed no test artifacts.

At epoch eight the compact BCE model had mean training AUC 0.596 and development AUC 0.466. Validation mean scores were 0.0845 for positive windows and 0.0865 for negative windows, with zero positives predicted at 0.5. Inverting the order would yield only 0.534 mean AUC. The model’s parameters moved and scores varied. The weakness is consistent with underfitting and transfer failure at the tested setting.

The unweighted historical residual encoder reaches 0.937 development AUC after eight epochs with identical waveform and label construction. This weighs against a waveform or label-order mismatch as the principal explanation. The experiment isolates the historical encoder bundle. Individual layers remain confounded. [Epoch diagnostics](evidence/development/learning_curves.csv)
