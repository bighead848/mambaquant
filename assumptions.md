# Assumptions Register

This file records all non-paper defaults used during the reproduction.

## Entries

### A-0001: Upstream repository bootstrap only
- Type: Engineering assumption
- Status: Active
- Scope: Stage 0
- Description: The repository starts from a scaffold and uses `environment/install.sh` to fetch official or widely accepted upstream implementations into `third_party/`.
- Why needed: The workspace was initially empty and required a reproducible bootstrap path.
- Affected outputs: Stage 0 environment setup and all later stages that depend on upstream code.
- Validation plan: Record commit hashes in `results/logs/stage0_env.log` after cloning.

### O-0001: Exact QMamba supplementary implementation details unavailable
- Type: Open issue
- Status: Open
- Scope: All stages after Stage 2
- Description: Bit allocation details and some implementation specifics may require inference from the main paper until supplementary material is obtained.
- Why needed: The execution contract explicitly states that some details may be unavailable.
- Affected outputs: Bit-setting defaults and some hook-path choices.
- Validation plan: Keep defaults aligned with the contract and document any alternative checks.
