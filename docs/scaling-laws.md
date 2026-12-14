## Training loss

![Training loss over 20 epochs, with a detailed view after epoch 1](../plots/training_loss.png)

The plot shows 220 logged batch losses, not full-epoch averages. Loss falls from
42.0532 on the first batch to 2.9965 on the final batch. The right panel zooms in
after epoch 1 so later improvements are visible. Validation loss was not recorded,
so this plot alone cannot establish whether the model is overfitting.

With 963,270 unique training tokens, the Chinchilla scaling law suggests a surprisingly small model. However, since you're training on a fixed dataset over multiple epochs, you can reasonably go larger.

1. Chinchilla scaling law
   The commonly used compute-optimal rule of thumb is approximately 20 training tokens per parameter.
   arXiv+1

\[
D\approx20N
\]

Therefore, for one epoch:
\[
N=\frac{963,270}{20}=\boxed{48,164}
\]

The rule is aroudn 20 tokens per parameter

(SopranosGPT) ➜ SopranosGPT git:(main) ✗ uv run python -m training.cpt
torch.Size([32, 256, 64])
147456
Training device: mps
Epoch 1, step 1/941: loss=42.0532
Epoch 1, step 101/941: loss=9.9787
Epoch 1, step 201/941: loss=8.0326
Epoch 1, step 301/941: loss=7.0474
Epoch 1, step 401/941: loss=5.6832
Epoch 1, step 501/941: loss=5.3612
Epoch 1, step 601/941: loss=5.2609
Epoch 1, step 701/941: loss=4.5982
Epoch 1, step 801/941: loss=4.4798
Epoch 1, step 901/941: loss=4.2592
Epoch 1, step 941/941: loss=5.5608
Epoch 2, step 1/941: loss=4.2469
Epoch 2, step 101/941: loss=4.0127
Epoch 2, step 201/941: loss=4.1238
Epoch 2, step 301/941: loss=3.8941
Epoch 2, step 401/941: loss=4.0966
Epoch 2, step 501/941: loss=3.7991
Epoch 2, step 601/941: loss=3.6481
Epoch 2, step 701/941: loss=3.7635
Epoch 2, step 801/941: loss=3.8674
Epoch 2, step 901/941: loss=3.9398
Epoch 2, step 941/941: loss=3.9858
Epoch 3, step 1/941: loss=3.7302
Epoch 3, step 101/941: loss=3.8887
Epoch 3, step 201/941: loss=3.7635
Epoch 3, step 301/941: loss=3.7631
Epoch 3, step 401/941: loss=3.8420
Epoch 3, step 501/941: loss=3.6596
Epoch 3, step 601/941: loss=3.7882
Epoch 3, step 701/941: loss=3.6843
Epoch 3, step 801/941: loss=3.8404
Epoch 3, step 901/941: loss=4.2382
Epoch 3, step 941/941: loss=3.6819
Epoch 4, step 1/941: loss=3.9135
Epoch 4, step 101/941: loss=3.6594
Epoch 4, step 201/941: loss=3.7474
Epoch 4, step 301/941: loss=3.7560
Epoch 4, step 401/941: loss=3.6918
Epoch 4, step 501/941: loss=3.6934
Epoch 4, step 601/941: loss=3.8266
Epoch 4, step 701/941: loss=4.0959
Epoch 4, step 801/941: loss=3.7629
Epoch 4, step 901/941: loss=3.7478
Epoch 4, step 941/941: loss=3.6546
Epoch 5, step 1/941: loss=3.7310
Epoch 5, step 101/941: loss=4.0230
Epoch 5, step 201/941: loss=3.4816
Epoch 5, step 301/941: loss=3.4643
Epoch 5, step 401/941: loss=3.4214
Epoch 5, step 501/941: loss=3.6434
Epoch 5, step 601/941: loss=3.5264
Epoch 5, step 701/941: loss=3.6454
Epoch 5, step 801/941: loss=3.6708
Epoch 5, step 901/941: loss=3.6872
Epoch 5, step 941/941: loss=3.7216
Epoch 6, step 1/941: loss=3.3731
Epoch 6, step 101/941: loss=3.5064
Epoch 6, step 201/941: loss=3.4767
Epoch 6, step 301/941: loss=3.5081
Epoch 6, step 401/941: loss=3.4110
Epoch 6, step 501/941: loss=3.4371
Epoch 6, step 601/941: loss=3.2760
Epoch 6, step 701/941: loss=3.4943
Epoch 6, step 801/941: loss=3.8110
Epoch 6, step 901/941: loss=3.4888
Epoch 6, step 941/941: loss=3.6817
Epoch 7, step 1/941: loss=3.5006
Epoch 7, step 101/941: loss=3.6004
Epoch 7, step 201/941: loss=3.4150
Epoch 7, step 301/941: loss=3.5965
Epoch 7, step 401/941: loss=3.3707
Epoch 7, step 501/941: loss=3.4412
Epoch 7, step 601/941: loss=3.6108
Epoch 7, step 701/941: loss=3.5711
Epoch 7, step 801/941: loss=3.6777
Epoch 7, step 901/941: loss=3.5866
Epoch 7, step 941/941: loss=3.3897
Epoch 8, step 1/941: loss=3.4563
Epoch 8, step 101/941: loss=3.4306
Epoch 8, step 201/941: loss=3.6930
Epoch 8, step 301/941: loss=3.4952
Epoch 8, step 401/941: loss=3.4661
Epoch 8, step 501/941: loss=3.6023
Epoch 8, step 601/941: loss=3.4581
Epoch 8, step 701/941: loss=3.5069
Epoch 8, step 801/941: loss=3.3546
Epoch 8, step 901/941: loss=3.6726
Epoch 8, step 941/941: loss=3.5461
Epoch 9, step 1/941: loss=3.5517
Epoch 9, step 101/941: loss=3.4460
Epoch 9, step 201/941: loss=3.4813
Epoch 9, step 301/941: loss=3.4675
Epoch 9, step 401/941: loss=3.5276
Epoch 9, step 501/941: loss=3.3608
Epoch 9, step 601/941: loss=3.2927
Epoch 9, step 701/941: loss=3.3638
Epoch 9, step 801/941: loss=3.3425
Epoch 9, step 901/941: loss=3.6165
Epoch 9, step 941/941: loss=3.2622
Epoch 10, step 1/941: loss=3.5348
Epoch 10, step 101/941: loss=3.4748
Epoch 10, step 201/941: loss=3.4347
Epoch 10, step 301/941: loss=3.4692
Epoch 10, step 401/941: loss=3.5347
Epoch 10, step 501/941: loss=3.3074
Epoch 10, step 601/941: loss=3.5308
Epoch 10, step 701/941: loss=3.4235
Epoch 10, step 801/941: loss=3.2893
Epoch 10, step 901/941: loss=3.3224
Epoch 10, step 941/941: loss=3.7050
Epoch 11, step 1/941: loss=3.2804
Epoch 11, step 101/941: loss=3.5738
Epoch 11, step 201/941: loss=3.7204
Epoch 11, step 301/941: loss=3.3678
Epoch 11, step 401/941: loss=3.3669
Epoch 11, step 501/941: loss=3.4581
Epoch 11, step 601/941: loss=3.3957
Epoch 11, step 701/941: loss=3.3561
Epoch 11, step 801/941: loss=3.4480
Epoch 11, step 901/941: loss=3.3596
Epoch 11, step 941/941: loss=3.2752
Epoch 12, step 1/941: loss=3.5249
Epoch 12, step 101/941: loss=3.4428
Epoch 12, step 201/941: loss=3.3915
Epoch 12, step 301/941: loss=3.5322
Epoch 12, step 401/941: loss=3.2980
Epoch 12, step 501/941: loss=3.4100
Epoch 12, step 601/941: loss=3.4375
Epoch 12, step 701/941: loss=3.4940
Epoch 12, step 801/941: loss=3.3836
Epoch 12, step 901/941: loss=3.3248
Epoch 12, step 941/941: loss=3.5545
Epoch 13, step 1/941: loss=3.4811
Epoch 13, step 101/941: loss=3.4951
Epoch 13, step 201/941: loss=3.2031
Epoch 13, step 301/941: loss=3.4633
Epoch 13, step 401/941: loss=3.5972
Epoch 13, step 501/941: loss=3.5640
Epoch 13, step 601/941: loss=3.5188
Epoch 13, step 701/941: loss=3.2167
Epoch 13, step 801/941: loss=3.2632
Epoch 13, step 901/941: loss=3.3723
Epoch 13, step 941/941: loss=3.5839
Epoch 14, step 1/941: loss=3.4081
Epoch 14, step 101/941: loss=3.3856
Epoch 14, step 201/941: loss=3.1958
Epoch 14, step 301/941: loss=3.4735
Epoch 14, step 401/941: loss=3.3637
Epoch 14, step 501/941: loss=3.3008
Epoch 14, step 601/941: loss=3.4364
Epoch 14, step 701/941: loss=3.2212
Epoch 14, step 801/941: loss=3.3576
Epoch 14, step 901/941: loss=3.3669
Epoch 14, step 941/941: loss=3.6542
Epoch 15, step 1/941: loss=3.2602
Epoch 15, step 101/941: loss=3.3011
Epoch 15, step 201/941: loss=3.3065
Epoch 15, step 301/941: loss=3.4547
Epoch 15, step 401/941: loss=3.3120
Epoch 15, step 501/941: loss=3.3057
Epoch 15, step 601/941: loss=3.2973
Epoch 15, step 701/941: loss=3.2729
Epoch 15, step 801/941: loss=3.3058
Epoch 15, step 901/941: loss=3.1976
Epoch 15, step 941/941: loss=3.4978
Epoch 16, step 1/941: loss=3.3318
Epoch 16, step 101/941: loss=3.3628
Epoch 16, step 201/941: loss=3.4594
Epoch 16, step 301/941: loss=3.4942
Epoch 16, step 401/941: loss=3.4242
Epoch 16, step 501/941: loss=3.5498
Epoch 16, step 601/941: loss=3.2491
Epoch 16, step 701/941: loss=3.3999
Epoch 16, step 801/941: loss=3.3013
Epoch 16, step 901/941: loss=3.3219
Epoch 16, step 941/941: loss=3.0033
Epoch 17, step 1/941: loss=3.1917
Epoch 17, step 101/941: loss=3.1926
Epoch 17, step 201/941: loss=3.3917
Epoch 17, step 301/941: loss=3.2306
Epoch 17, step 401/941: loss=3.2329
Epoch 17, step 501/941: loss=3.3687
Epoch 17, step 601/941: loss=3.2375
Epoch 17, step 701/941: loss=3.2351
Epoch 17, step 801/941: loss=3.3966
Epoch 17, step 901/941: loss=3.2946
Epoch 17, step 941/941: loss=3.3786
Epoch 18, step 1/941: loss=3.3313
Epoch 18, step 101/941: loss=3.4765
Epoch 18, step 201/941: loss=3.2458
Epoch 18, step 301/941: loss=3.1457
Epoch 18, step 401/941: loss=3.2848
Epoch 18, step 501/941: loss=3.3772
Epoch 18, step 601/941: loss=3.2074
Epoch 18, step 701/941: loss=3.2730
Epoch 18, step 801/941: loss=3.4370
Epoch 18, step 901/941: loss=3.2876
Epoch 18, step 941/941: loss=2.9680
Epoch 19, step 1/941: loss=3.3025
Epoch 19, step 101/941: loss=3.4102
Epoch 19, step 201/941: loss=3.2602
Epoch 19, step 301/941: loss=3.2909
Epoch 19, step 401/941: loss=3.1665
Epoch 19, step 501/941: loss=3.0816
Epoch 19, step 601/941: loss=3.2799
Epoch 19, step 701/941: loss=3.2392
Epoch 19, step 801/941: loss=3.1687

Epoch 19, step 901/941: loss=3.1499
Epoch 19, step 941/941: loss=3.1935
Epoch 20, step 1/941: loss=3.3338
Epoch 20, step 101/941: loss=3.2727
Epoch 20, step 201/941: loss=3.3126
Epoch 20, step 301/941: loss=3.2377
Epoch 20, step 401/941: loss=3.3245
Epoch 20, step 501/941: loss=3.1528
Epoch 20, step 601/941: loss=3.3000
Epoch 20, step 701/941: loss=3.5653
Epoch 20, step 801/941: loss=3.1566
Epoch 20, step 901/941: loss=3.1762
Epoch 20, step 941/941: loss=2.9965
