# S3-KERNEL-OE results

The owner stopped the search after the fifth `_s3_dot_u8u8` iteration. All five GPT-6.2-Sol candidates passed the integer oracle. The fifth candidate won at **327,287** median cycles per 32-dot pass, down from **331,551** (**1.29%** fewer cycles) [CEmu-standin-rom]. The result falsifies the 5% dot prediction. No mutation iterations ran for the standalone decode or row searches.

The winning patch streams operands through general registers, accumulates in IX, and processes 64 pairs per loop pass with a half-pass entry for odd block counts. It also replaces the fused helper's five-instruction lookup index calculation with an XOR-mask-XOR sequence. In a cross-kernel rerun, the same patch matched all checked outputs. The standalone decode pass stayed at 356,766 cycles and the archive row pass dropped from 852,592 to 821,464 cycles (3.65%) [CEmu-standin-rom]. The archive row number includes the fused helper edits and does not establish a gain from the dot changes alone.

The full ECLCHAT candidate compiled to 23,948 bytes versus 24,101 bytes for the seed [host]. The patch is available in this experiment directory. The winning source was installed in the production kernel file and reproduced the same results in isolated builds. Whole-token performance was not measured.

`results.csv` records the five candidates and seed. `summary.json` records the winner reruns. The first app-server adapter stalled before returning a candidate. The five completed calls used the signed-in Codex CLI with the same model.
