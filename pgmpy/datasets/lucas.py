import io

import pandas as pd

from pgmpy.base import DAG
from pgmpy.datasets._base import _BaseDataset

# ---------------------------------------------------------------------------
# Shared causal structure for the LUCAS family of datasets
# ---------------------------------------------------------------------------
# Edges of the unmanipulated LUCAS causal DAG.
_LUCAS_EDGES = [
    ("Anxiety", "Smoking"),
    ("Peer_Pressure", "Smoking"),
    ("Smoking", "Yellow_Fingers"),
    ("Genetics", "Lung_Cancer"),
    ("Smoking", "Lung_Cancer"),
    ("Genetics", "Attention_Disorder"),
    ("Allergy", "Coughing"),
    ("Lung_Cancer", "Coughing"),
    ("Lung_Cancer", "Fatigue"),
    ("Coughing", "Fatigue"),
    ("Attention_Disorder", "Car_Accident"),
    ("Fatigue", "Car_Accident"),
]

# All 12 node names in the LUCAS datasets (column order matches original data).
_LUCAS_NODES = [
    "Lung_Cancer",
    "Smoking",
    "Yellow_Fingers",
    "Anxiety",
    "Peer_Pressure",
    "Genetics",
    "Attention_Disorder",
    "Born_an_Even_Day",
    "Car_Accident",
    "Fatigue",
    "Allergy",
    "Coughing",
]


def _build_lucas_dag(remove_edges=None):
    """Return the LUCAS causal DAG, optionally with a subset of edges removed.

    Parameters
    ----------
    remove_edges : list of (str, str), optional
        Edges to remove from the unmanipulated DAG (e.g., incoming edges of
        manipulated nodes in an interventional variant).

    Returns
    -------
    pgmpy.base.DAG
    """
    dag = DAG()
    dag.add_nodes_from(_LUCAS_NODES)
    edges = [e for e in _LUCAS_EDGES if e not in (remove_edges or [])]
    dag.add_edges_from(edges)
    return dag


# ---------------------------------------------------------------------------
# LUCAS0 – unmanipulated distribution
# ---------------------------------------------------------------------------
class Lucas0(_BaseDataset):
    """LUCAS0: Lung Cancer Simple set (unmanipulated training distribution).

    A toy dataset generated artificially by a causal Bayesian network with 12
    binary variables modelling a medical scenario for lung-cancer diagnosis.
    Both training and test data follow the same unmanipulated joint
    distribution.  The target variable is ``Lung_Cancer``.

    Variables
    ---------
    Lung_Cancer (target), Smoking, Yellow_Fingers, Anxiety, Peer_Pressure,
    Genetics, Attention_Disorder, Born_an_Even_Day, Car_Accident, Fatigue,
    Allergy, Coughing.

    References
    ----------
    .. [1] Guyon, I. (2008). Causality Workbench – LUCAS.
           http://www.causality.inf.ethz.ch/data/LUCAS.html
    .. [2] Guyon, I. et al. (2010). Design and Analysis of the Causation and
           Prediction Challenge. JMLR W&CP 6:1-33.
    """

    _tags = {
        "name": "lucas0",
        "n_variables": 12,
        "n_samples": 2000,
        "has_ground_truth": True,
        "has_expert_knowledge": False,
        "has_missing_data": False,
        "has_index_col": False,
        "is_simulated": True,
        "is_interventional": False,
        "is_discrete": True,
        "is_continuous": False,
        "is_mixed": False,
        "is_ordinal": False,
    }

    base_url = (
        "https://raw.githubusercontent.com/pgmpy/example_datasets/refs/heads/main/"
        "simulated/lucas/"
    )
    data_url = base_url + "data/lucas0.train.txt"
    ground_truth_url = None
    expert_knowledge_url = None

    categorical_variables = _LUCAS_NODES
    ordinal_variables = dict()

    @classmethod
    def load_ground_truth(cls) -> DAG:
        return _build_lucas_dag()


# ---------------------------------------------------------------------------
# LUCAS1 – manipulated test distribution (4 variables intervened upon)
# ---------------------------------------------------------------------------
_LUCAS1_MANIPULATED = {"Yellow_Fingers", "Smoking", "Fatigue", "Attention_Disorder"}
_LUCAS1_REMOVE_EDGES = [e for e in _LUCAS_EDGES if e[1] in _LUCAS1_MANIPULATED]


class Lucas1(_BaseDataset):
    """LUCAS1: LUCAS with a partially-manipulated test distribution.

    Same training data as LUCAS0, but the test set is generated after an
    external agent **intervenes** on four variables:
    ``Yellow_Fingers``, ``Smoking``, ``Fatigue``, and ``Attention_Disorder``.
    Intervening on a variable severs its incoming edges (do-calculus ``do()``
    operator), so the Markov blanket of ``Lung_Cancer`` shrinks relative to
    LUCAS0.

    References
    ----------
    .. [1] Guyon, I. (2008). Causality Workbench – LUCAS.
           http://www.causality.inf.ethz.ch/data/LUCAS.html
    """

    _tags = {
        "name": "lucas1",
        "n_variables": 12,
        "n_samples": 4000,
        "has_ground_truth": True,
        "has_expert_knowledge": False,
        "has_missing_data": False,
        "has_index_col": False,
        "is_simulated": True,
        "is_interventional": True,
        "is_discrete": True,
        "is_continuous": False,
        "is_mixed": False,
        "is_ordinal": False,
    }

    base_url = (
        "https://raw.githubusercontent.com/pgmpy/example_datasets/refs/heads/main/"
        "simulated/lucas/"
    )
    data_url = base_url + "data/lucas1.test.txt"
    ground_truth_url = None
    expert_knowledge_url = None

    categorical_variables = _LUCAS_NODES
    ordinal_variables = dict()

    @classmethod
    def load_ground_truth(cls) -> DAG:
        """Return the post-intervention DAG for LUCAS1.

        Incoming edges to the four manipulated nodes are removed, leaving only
        edges whose target is a non-manipulated variable.
        """
        return _build_lucas_dag(remove_edges=_LUCAS1_REMOVE_EDGES)


# ---------------------------------------------------------------------------
# LUCAS2 – all non-target variables manipulated
# ---------------------------------------------------------------------------
_LUCAS2_MANIPULATED = set(_LUCAS_NODES) - {"Lung_Cancer"}
_LUCAS2_REMOVE_EDGES = [e for e in _LUCAS_EDGES if e[1] in _LUCAS2_MANIPULATED]


class Lucas2(_BaseDataset):
    """LUCAS2: LUCAS with all non-target variables manipulated.

    Same training data as LUCAS0.  In the test distribution **every** variable
    except ``Lung_Cancer`` is intervened upon, so only the direct causes of
    the target (``Genetics`` and ``Smoking``) retain a connection to it.  This
    variant is designed to identify direct causes of the target.

    References
    ----------
    .. [1] Guyon, I. (2008). Causality Workbench – LUCAS.
           http://www.causality.inf.ethz.ch/data/LUCAS.html
    """

    _tags = {
        "name": "lucas2",
        "n_variables": 12,
        "n_samples": 4000,
        "has_ground_truth": True,
        "has_expert_knowledge": False,
        "has_missing_data": False,
        "has_index_col": False,
        "is_simulated": True,
        "is_interventional": True,
        "is_discrete": True,
        "is_continuous": False,
        "is_mixed": False,
        "is_ordinal": False,
    }

    base_url = (
        "https://raw.githubusercontent.com/pgmpy/example_datasets/refs/heads/main/"
        "simulated/lucas/"
    )
    data_url = base_url + "data/lucas2.test.txt"
    ground_truth_url = None
    expert_knowledge_url = None

    categorical_variables = _LUCAS_NODES
    ordinal_variables = dict()

    @classmethod
    def load_ground_truth(cls) -> DAG:
        """Return the post-intervention DAG for LUCAS2.

        After intervening on every variable except Lung_Cancer, only
        ``Genetics → Lung_Cancer`` and ``Smoking → Lung_Cancer`` survive.
        """
        return _build_lucas_dag(remove_edges=_LUCAS2_REMOVE_EDGES)


# ---------------------------------------------------------------------------
# _LucaPBase – shared base for all LUCAP datasets
# ---------------------------------------------------------------------------
class _LucaPBase(_BaseDataset):
    """Internal base class shared by all LUCAP variants.

    Overrides ``load_dataframe`` to cast every column to ``category`` dtype,
    since probe column names are not known ahead of time and vary across files.
    Follows the same pattern as ``_CovarianceMixin`` in this module.
    """

    base_url = (
        "https://raw.githubusercontent.com/pgmpy/example_datasets/refs/heads/main/"
        "simulated/lucas/"
    )
    ground_truth_url = None
    expert_knowledge_url = None
    categorical_variables = []
    ordinal_variables = dict()

    @classmethod
    def load_dataframe(cls) -> pd.DataFrame:
        """Load the dataset and convert all binary columns to ``category`` dtype."""
        raw_data = cls._get_raw_data("data", cls.data_url)
        df = pd.read_csv(io.BytesIO(raw_data), sep="\t")
        for col in df.columns:
            df[col] = df[col].astype("category")
        return df


# ---------------------------------------------------------------------------
# LUCAP0 – unmanipulated distribution WITH probe variables
# ---------------------------------------------------------------------------
class LucaP0(_LucaPBase):
    """LUCAP0: LUCAS with artificial probe variables (unmanipulated).

    Extends LUCAS0 by adding ``T`` artificial *probe* variables that are
    non-causes of the target but may be descendants of real variables.  The
    probes and real variables are shuffled so their identity is not immediately
    obvious.  Training and test data follow the same joint distribution.

    This variant is used to evaluate causal discovery when manipulations of
    real variables are infeasible: the Fscore measures how well a method
    separates probe variables (known non-causes) from real variables.

    References
    ----------
    .. [1] Guyon, I. (2008). Causality Workbench – LUCAP.
           http://www.causality.inf.ethz.ch/data/LUCAS.html
    """

    _tags = {
        "name": "lucap0",
        "n_variables": 20,
        "n_samples": 2000,
        "has_ground_truth": False,
        "has_expert_knowledge": False,
        "has_missing_data": False,
        "has_index_col": False,
        "is_simulated": True,
        "is_interventional": False,
        "is_discrete": True,
        "is_continuous": False,
        "is_mixed": False,
        "is_ordinal": False,
    }

    data_url = _LucaPBase.base_url + "data/lucap0.train.txt"


# ---------------------------------------------------------------------------
# LUCAP1 – probes manipulated (intervention set 1)
# ---------------------------------------------------------------------------
class LucaP1(_LucaPBase):
    """LUCAP1: LUCAP with all probe variables manipulated (first variant).

    Same training data as LUCAP0.  In the test distribution all probe
    variables are intervened upon (their parent edges are severed).  Since
    probes are non-causes of the target, none should be predictive after the
    intervention.  The fraction of probes selected by a feature-selection
    method measures the quality of causal discovery.

    References
    ----------
    .. [1] Guyon, I. (2008). Causality Workbench – LUCAP.
           http://www.causality.inf.ethz.ch/data/LUCAS.html
    """

    _tags = {
        "name": "lucap1",
        "n_variables": 20,
        "n_samples": 4000,
        "has_ground_truth": False,
        "has_expert_knowledge": False,
        "has_missing_data": False,
        "has_index_col": False,
        "is_simulated": True,
        "is_interventional": True,
        "is_discrete": True,
        "is_continuous": False,
        "is_mixed": False,
        "is_ordinal": False,
    }

    data_url = _LucaPBase.base_url + "data/lucap1.test.txt"


# ---------------------------------------------------------------------------
# LUCAP2 – probes manipulated (intervention set 2)
# ---------------------------------------------------------------------------
class LucaP2(_LucaPBase):
    """LUCAP2: LUCAP with all probe variables manipulated (second variant).

    Identical setup to LUCAP1 but the probes are set to different values,
    providing a second test scenario.  As in LUCAP1, none of the (manipulated)
    probes should be predictive of the target.

    References
    ----------
    .. [1] Guyon, I. (2008). Causality Workbench – LUCAP.
           http://www.causality.inf.ethz.ch/data/LUCAS.html
    """

    _tags = {
        "name": "lucap2",
        "n_variables": 20,
        "n_samples": 4000,
        "has_ground_truth": False,
        "has_expert_knowledge": False,
        "has_missing_data": False,
        "has_index_col": False,
        "is_simulated": True,
        "is_interventional": True,
        "is_discrete": True,
        "is_continuous": False,
        "is_mixed": False,
        "is_ordinal": False,
    }

    data_url = _LucaPBase.base_url + "data/lucap2.test.txt"
