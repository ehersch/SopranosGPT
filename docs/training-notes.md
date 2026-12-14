# Here is my training data

(SopranosGPT) ➜ SopranosGPT git:(main) ✗ uv run python -m training.cpt
torch.Size([32, 256, 64])
147456
Epoch 1, step 1/941: loss=40.5990
Epoch 1, step 101/941: loss=9.7226
Epoch 1, step 201/941: loss=7.9765
Epoch 1, step 301/941: loss=6.4720
Epoch 1, step 401/941: loss=5.8280
Epoch 1, step 501/941: loss=4.7552
Epoch 1, step 601/941: loss=5.2780
Epoch 1, step 701/941: loss=4.5263
Epoch 1, step 801/941: loss=4.7894
Epoch 1, step 901/941: loss=4.3259
Epoch 1, step 941/941: loss=5.6087

Should play around with larger effective batch size.
After training a compute-optimal Sopranos model, play around with my own scaling curves

PLay around with findingn criticla batch size
