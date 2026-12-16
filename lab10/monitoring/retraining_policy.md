# Retraining trigger policy

The deployment prototype does not retrain automatically. It raises evidence for a human-reviewed retraining decision.

Trigger a retraining review when either condition is met:

1. A drift alert (`KS p-value < 0.01`) is observed on three consecutive days.
2. A labelled evaluation set shows accuracy more than 5 percentage points below the validated baseline.

Procedure:
1. Preserve the current model and logs.
2. Validate data quality and confirm that the drift is not caused by a logging or preprocessing defect.
3. Retrain using a versioned training dataset and fixed split/seed.
4. Evaluate against the same fixed regression set and compare latency, model size, and accuracy.
5. Deploy only if regression tests pass and the new artifact is versioned; retain rollback access to the previous model.

A single drift alert is not sufficient for automatic replacement of a production model.
