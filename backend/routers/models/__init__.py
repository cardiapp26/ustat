from fastapi import APIRouter
from .linear import router as linear_router
from .logistic import router as logistic_router
from .km import router as km_router
from .cox_ph import router as cox_ph_router
from .rcs import router as rcs_router
from .cox_rcs import router as cox_rcs_router
from .cox_tables import router as cox_tables_router
from .glm import router as glm_router
from .count import router as count_router
from .life_table import router as life_table_router
from .multi_outcome_regression import router as multi_outcome_regression_router
from .multinomial import router as multinomial_router
from .psm_iptw import router as psm_iptw_router
from .sensitivity import router as sensitivity_router

# Aggregate all modular model sub-routers under a unified parent router.
# This router will be included in main.py with the prefix "/api/models".
router = APIRouter()

router.include_router(linear_router)
router.include_router(logistic_router)
router.include_router(km_router)
router.include_router(cox_ph_router)
router.include_router(rcs_router)
router.include_router(cox_rcs_router)
router.include_router(cox_tables_router)
router.include_router(glm_router)
router.include_router(count_router)
router.include_router(life_table_router)
router.include_router(multi_outcome_regression_router)
router.include_router(multinomial_router)
router.include_router(psm_iptw_router)
router.include_router(sensitivity_router)
