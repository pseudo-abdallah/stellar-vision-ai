simulated_star_fields.npz: 2,000 independent synthetic 128x128 star scenes.
Arrays: images uint8 (2000,128,128), centres float32 (2000,40,2),
parameters float32 (2000,40,2) [peak amplitude, Gaussian sigma],
backgrounds float32 (2000,2) [background level, noise SD],
counts int16 (2000,), seeds int64 (2000,).
Centres are padded with [-1,-1] beyond each scene's count.
Split by record index: 0..1399 train, 1400..1699 validation, 1700..1999 test.
The test split is reserved and not evaluated in the checkpoint.
Images converted to float32/255 before training or evaluation.
The generator can reproduce every image using the stored seed.
