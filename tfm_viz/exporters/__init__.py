from . import kumo_tabular, tabicl_v2, tabpfn_v1

# The web app opens the first model of the chosen task.
REGISTRY = {
    "tabpfn_v1": tabpfn_v1,
    "kumo_tabular": kumo_tabular,
    "tabicl_v2_classifier": tabicl_v2.CLASSIFIER,
    "tabicl_v2_regressor": tabicl_v2.REGRESSOR,
}
