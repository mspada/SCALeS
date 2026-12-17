"""
Stages 1-2 in one call: generate supply chains with plain-language settings or with every parameter of the model.

Output: supply_chains/generated.json
No solver needed.
"""

from pathlib import Path

from scales import GenerationParams, Profile, config, generate

config.set_output_root(Path(__file__).resolve().parents[1])

# 1. Plain-language settings.
result = generate(firms=200, tiers=5, suppliers_per_firm=3, seed=1)
print(result, "\n")

# 2. All parameters of the model are available under the names used in SupplyChainBackbone and ScbConverter.
params = GenerationParams(size=[10, 20, 10, 1], beta={(2, 3): 10}, tau=2.2, t_cost_base=80, seed=43)
print(generate(params), "\n")

# 3. Values for an industry, from published data.
print(Profile.load("automotive"), "\n")
print(generate("automotive", firms=300, seed=1), "\n")

# 4. Variations of existing parameters.
larger = params.with_(firms=400)                      # same shape, more producers
print("Layers of the larger network:", larger.layer_sizes)

# 5. The JSON file contains the parameters, so an instance can be reproduced or varied later.
path = result.to_json(str(config.supply_chains_dir() / "generated.json"))
again = generate(GenerationParams.from_json(path))
print("Reproduced from", path, ":", again.converter.to_json_str() == result.converter.to_json_str())

# print(GenerationParams().describe())                # all parameters with default values and descriptions
# result.to_supply_chain(duration=80)                 # continue with stage 3
