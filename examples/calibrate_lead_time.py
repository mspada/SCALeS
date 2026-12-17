"""
Finding parameters for a given total lead time: one time step stands for one day.

No solver needed. Takes about 10 seconds.
"""

from scales import calibrate, generate

# 44.2 days in total, 13.3 of them (30 %) in transport: the example in the reference data of the automotive profile.
result = calibrate("automotive", {"total_lead_time": 44.2, "transport_share": 0.3}, firms=100)
print(result, "\n")

# The calibrated parameters work like any others. Single networks vary around the target.
network = generate(result.params, seed=1)
print(network, "\n")
print(network.metrics)

# result.params.to_json("my_parameters.json")       # keep them; load with GenerationParams.from_json
