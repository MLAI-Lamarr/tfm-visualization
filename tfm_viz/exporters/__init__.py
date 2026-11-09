from . import kumo_tabular, tabpfn_v1

# The web app opens the first model.
REGISTRY = {
    "tabpfn_v1": tabpfn_v1,
    "kumo_tabular": kumo_tabular,
}
