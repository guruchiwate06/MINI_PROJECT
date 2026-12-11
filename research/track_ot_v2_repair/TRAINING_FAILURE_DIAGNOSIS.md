# Training failure diagnosis

Diagnose the weak standalone compact score before attributing the loss to spatial processing. The parent’s near-chance window AUC is measured before fusion, spatial adjustment or referral selection. Its training logs were not retained per epoch in the released aggregate. The repair records classwise loss, logit dispersion, ranking, averaged scores, optimizer updates and gradient norms per fold and seed.

The first RTX attempt exposed an implementation constraint in PyTorch’s deterministic mode. The historical adaptive-pool CUDA backward kernel raised an error after both compact controls ran. The corrected trial computes the same 16 averaging bins from integer floor and ceiling boundaries with deterministic reductions. CPU forward and backward parity passed for divisible and nondivisible lengths. The failed launch preceded the final selection and accessed no test artifacts.
