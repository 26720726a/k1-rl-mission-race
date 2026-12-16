Placeholder directory. policies/ai_sapiens_sim2real/config/k1_mission_config.yaml names the asset "mimic/jump"
and sim/practice.py checks that the directory exists, but the jump policy actually used is policies/runs/jump130
(K1_PORT_JUMP=jump130, the default). The practice-map jump policy (jump_50_50) is not shipped.
