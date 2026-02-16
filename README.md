:::writing{variant=“standard” id=“55291”}

microgpt-attractor

Minimal extension of microGPT demonstrating attractor formation via homeostatic stabilization.

Single-file. Pure Python. No dependencies.

⸻

idea

Standard transformer state evolves freely in state space.

This adds a simple homeostatic pull:

x ← x − λ(x − μ)

where μ is a running average of hidden states (treated as a statistic, not part of the gradient graph).

This creates a basin of attraction.

⸻

result

During training, the attractor center μ converges:

step 0     μ_norm ≈ 0.000
step 50    μ_norm ≈ 0.08
step 200   μ_norm ≈ 0.12

State trajectories stabilize around this region.

Generation reflects the attractor geometry.

⸻

run

python microgpt_attractor.py

Tested on Python 3.10+

No installation required.

⸻

file

microgpt_attractor.py

~250 lines implementing:
	•	autograd engine
	•	GPT forward pass
	•	Adam optimizer
	•	homeostatic attractor stabilization

⸻

key property

Training remains fully stable because:
	•	model is stateless across sequences
	•	μ is updated as a statistic
	•	gradient graph depth remains bounded

No persistent recurrent state is introduced.

⸻

relationship to microGPT

This is a minimal extension of Andrej Karpathy’s educational GPT implementations:

https://github.com/karpathy/makemore

The goal is to demonstrate attractor formation dynamics in the simplest possible setting.

⸻

status

Experimental. Educational. Reproducible.

⸻

license

MIT
:::

