# DFlash2 selector head for SGLang serving

This example ships the frozen post-draft head and the measured complete-round H800 TP4 costs for active batch sizes 1 through 32 (336 measured batch/budget pairs). Both files are local to the checkout. Supply the matching target and DFlash2 draft checkpoints separately.

From a checkout installed with SGLang's standard CUDA serving dependencies, start the server with the target model's usual settings and these options. The profile used a BF16 activation / MXFP4 target, FA3, Marlin MoE, TP4/EP4, and the unquantized DFlash2 step60000 D16 selector draft. Keep the same graph tiers when using these costs.

```sh
ASSETS="$PWD/examples/dflash2_h800"
SGLANG_RAGGED_VERIFY_MODE=compact SGLANG_DSPARK_CONFIDENCE_RELAY_LAG_STEPS=2 \
python -m sglang.launch_server \
  --model-path "$TARGET_MODEL" --speculative-draft-model-path "$DRAFT_MODEL" \
  --speculative-algorithm DFLASH --speculative-num-draft-tokens 16 \
  --speculative-dflash-acceptance-head-path "$ASSETS/acceptance-head.pt" \
  --speculative-dspark-sps-table-path "$ASSETS/h800-tp4-cost.json" \
  --tp-size 4 --ep-size 4 --attention-backend fa3 --moe-runner-backend marlin \
  --quantization mxfp4 --dtype bfloat16 --speculative-draft-model-quantization unquant \
  --max-running-requests 32 --context-length 98304 \
  --cuda-graph-bs-decode 1 2 3 4 5 6 7 8 10 12 14 16 20 24 28 32 \
  --served-model-name dflash-dspark --port 30000
```

```sh
curl http://localhost:30000/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"dflash-dspark","prompt":"The next prime after 7 is","temperature":1,"max_tokens":32}'
```

After the selector samples a path, the head scores each position using its 4096-dimensional hidden state and its 512-dimensional selector context for the actual predecessor. Position-specific temperatures are part of the checkpoint. The planner uses lagged cumulative survival probabilities to select an anchor-inclusive budget from the measured row for the actual batch size. Current probabilities drive native compact prefix allocation. The target verifier retains its sampling and KV commit logic. Reprofile complete-round costs if hardware, parallelism, kernels or model configuration change. The weights expect the original feature representation and unshifted D16 selector.

CPU checks exercise the deployed head and every measured batch size. A matching four-GPU run is needed to establish end-to-end throughput for this upstream port.
