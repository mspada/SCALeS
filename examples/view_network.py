"""
Opens an interactive view of a generated supply chain in the browser.

Output: networks/viewer/supply_chain.html
No solver needed.
"""

from pathlib import Path

from scales import config, generate

config.set_output_root(Path(__file__).resolve().parents[1])

network = generate("automotive", firms=300, seed=1)
print(network)
print("Written to", network.view())

# view("supply_chains/example_mid.json")       # from scales import view: the same for a saved supply chain
