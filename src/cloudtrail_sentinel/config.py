from dataclasses import dataclass

# Fenetre temporelle d'agregation et plage horaire consideree "hors heures"
WINDOW_SIZE: str = "10min"
OFF_HOURS_START: int = 22
OFF_HOURS_END: int = 6

# Socle minimal des 8 champs attendus dans chaque log CloudTrail (valide par schemas.py)
REQUIRED_LOG_FIELDS: tuple[str, ...] = (
    "eventID",
    "eventTime",
    "eventName",
    "eventSource",
    "awsRegion",
    "sourceIPAddress",
    "userIdentity",
    "errorCode",
)

# Valeurs du champ eventName associees aux actions IAM sensibles (escalade / persistance)
SENSITIVE_IAM_ACTIONS: tuple[str, ...] = (
    "AttachUserPolicy",
    "AttachRolePolicy",
    "PutUserPolicy",
    "PutRolePolicy",
    "CreatePolicyVersion",
    "CreateUser",
    "CreateAccessKey",
    "CreateLoginProfile",
    "UpdateAssumeRolePolicy",
    "PassRole",
)

# Valeurs du champ eventName associees a la reconnaissance / inventaire IAM
RECON_IAM_ACTIONS: tuple[str, ...] = (
    "ListUsers",
    "ListRoles",
    "GetAccountSummary",
    "SimulatePrincipalPolicy",
)

# Etiquettes de verite terrain (stockees hors logs bruts pour eviter toute fuite)
SCENARIO_LABELS: tuple[str, ...] = ("NORMAL", "S1-A", "S1-B", "S1-C")

# Contrat des 10 features calculees par (identity, window_start) dans features.py
FEATURE_COLUMNS: tuple[str, ...] = (
    "event_count",
    "sensitive_action_count",
    "recon_action_count",
    "error_count",
    "access_denied_count",
    "access_denied_ratio",
    "unique_ips_count",
    "new_ip_flag",
    "off_hours_ratio",
    "volume_ratio_to_baseline",
)

# Seuils de base utilises par les heuristiques (baseline)
DEFAULT_HEURISTIC_THRESHOLDS: dict[str, float] = {
    "sensitive_action_min": 2.0,
    "recon_action_min": 6.0,
    "access_denied_ratio_min": 0.4,
    "volume_multiplier_max": 3.0,
}


@dataclass(frozen=True)
class IdentityProfile:
    identity: str
    role_type: str
    home_region: str
    home_ips: tuple[str, ...]
    expected_events_per_window: int


# Profils de reference pour distinguer activite normale et derive
IDENTITY_PROFILES: dict[str, IdentityProfile] = {
    "el_arfaoui_taha": IdentityProfile(
        identity="el_arfaoui_taha",
        role_type="dev_calme",
        home_region="eu-west-1",
        home_ips=("198.51.100.10",),
        expected_events_per_window=4,
    ),
    "bouallaoui_khadija": IdentityProfile(
        identity="bouallaoui_khadija",
        role_type="ops_ponctuel",
        home_region="eu-west-1",
        home_ips=("198.51.100.20", "198.51.100.21"),
        expected_events_per_window=12,
    ),
    "idriss_moumen": IdentityProfile(
        identity="idriss_moumen",
        role_type="ci_pipeline",
        home_region="eu-west-1",
        home_ips=("203.0.113.50",),
        expected_events_per_window=20,
    ),
}