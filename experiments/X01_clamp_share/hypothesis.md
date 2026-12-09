# X01 hypothesis: share of firings at the clamp maximum [host]

Setup: collect on the 133 selection rows (teacher-forced full conversations, inputs = token_ids[:-1]), student
build/S3-T19b/student_best.pt, config train/configs/stage3_final.json, device mps. Firing = final hidden code != 0
entering the down projection. Clamp maximum = code 255 = 3.984375 at scale 64.

Prediction: fewer than 10% of all firings (summed over all 6 layers x 4 experts) sit at code 255.
Falsifying number: 10% or more of firings at code 255 (hypothesis wrong). Also reported per layer.
Precondition: baseline 76/133 on both decode paths must reproduce; otherwise nothing here is used.
