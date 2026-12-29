"""This class defines key analytical routines for calculating the energy availability for
a wind plant using operational data. Availability losses are calculated per turbine up to
an hourly time resolution and can be aggregated to a plant level per day, month, or year.
"""

from __future__ import annotations

from copy import deepcopy

import attrs
import numpy as np
import pandas as pd
import numpy.typing as npt
from attrs import field

from openoa.plant import PlantData, convert_to_list
from openoa.schema import FromDictMixin, ResetValuesMixin
from openoa.logging import logging, logged_method_call
from openoa.utils.plot import set_styling
from openoa.utils.power_curve.functions import gam_3param
from openoa.analysis._analysis_validators import validate_reanalysis_selections


logger = logging.getLogger(__name__)
set_styling()

NDArrayFloat = npt.NDArray[np.float64]

MINUTES_PER_HOUR = 60
HOURS_PER_DAY = 24


class AvailabilityLosses(FromDictMixin, ResetValuesMixin):
    """Energy Availability."""

    plant: PlantData = field(converter=deepcopy, validator=attrs.validators.instance_of(PlantData))
    start_date: str | pd.Timestamp = field(default=None)
    end_date: str | pd.Timestamp = field(default=None)
    reanalysis_products: list[str] = field(
        default=None,
        converter=convert_to_list,
        validator=(
            attrs.validators.deep_iterable(
                iterable_validator=attrs.validators.instance_of(list),
                member_validator=attrs.validators.instance_of((str, type(None))),
            ),
            validate_reanalysis_selections,
        ),
    )
    run_parameters: list[str] = field(
        init=False,
        default=[],
    )

    # Internally created attributes need to be given a type before usage
    turbine_ids: list[str] = field(init=False)
    wind_direction_asset_ids: list[str] = field(init=False)
    inputs: pd.DataFrame = field(init=False)
    aggregate_df: pd.DataFrame = field(init=False)
    availability_mask: pd.DataFrame = field(init=False)
    scada_quality_mask: pd.DataFrame = field(init=False)

    @logged_method_call
    def __attrs_post_init__(self):
        """Initialize logging and post-initialization setup steps."""
        if {"AvailabilityLosses", "all"}.intersection(self.plant.analysis_type) == set():
            self.plant.analysis_type.append("AvailabilityLosses")

        # Ensure the data are up to spec before continuing with initialization
        self.plant.validate()

        logger.info("Initializing Availability Loss Object")

        # set default start and end dates if undefined
        if self.start_date is None:
            self.start_date = self.plant.scada.index.get_level_values("time").min()

        if self.end_date is None:
            self.end_date = self.plant.scada.index.get_level_values("time").max()

        self.turbine_ids = list(self.plant.turbine_ids)

        if (self.wind_direction_asset_ids is None) & (self.wind_direction_data_type == "scada"):
            self.wind_direction_asset_ids = self.turbine_ids
        elif (self.wind_direction_asset_ids is None) & (self.wind_direction_data_type == "tower"):
            self.wind_direction_asset_ids = list(self.plant.tower_ids)

    def process_status_codes(self):
        """Filters the turbine data for valid turbine available times.

        Exclusions are as follows:

        - Utility issues
        - Operator intervention
        - External curtailment
        - Customer stoppage
        - WD curtailment

        Creates the following objects
        - availability_mask: basic filtering object for where the data should be counted as available.
        """
        self.availability_mask = pd.DataFrame()

    def process_scada_data(self):
        """Filters the turbine data to ensure sufficient data quality.

        - Turbine not reporting WS or power
        - No meter/curtail data
        - Power >= limits of uncertainty
        - Sufficiently matching SCADA/met/meter resolutions

        Creates the following objects
        - quality_mask: basic filtering object for where the SCADA should be used for estimating a power curve.
        """
        self.scada_quality_mask = pd.DataFrame()

    def process_met_mast_data(self):
        """Filters the meteorological mast data to ensure sufficient data quality for ws/wd readings.
        Appends the ws/wd/air density data to ``aggregate_df``.

        - Turbine not reporting WS or power
        - No meter/curtail data
        - Power >= limits of uncertainty
        - Sufficiently matching SCADA/met/meter resolutions
        """

    def process_reanalysis_data(self):
        """Calculates the density-corrected wind speed.
        Appends the ws/wd/air density data to ``aggregate_df``.
        """

    def calculate_aggregate_dataframe(self):
        """Performs all pre-processing steps required for the status, SCADA, and reanalysis data.

        1. Status code filtering
        2. Data quality filtering
        3. Data infill
        """
        self.process_status_codes()
        self.process_scada_data()
        self.process_met_mast_data()
        self.process_reanalysis_data()

    def estimate_expected_production(self):
        """Estimate turbine power per wd/ws bin and compute expected power.

        1. Create per-turbine 3param power curve
        2. Create estimate of equivalent production
        """
        self.turbine_models = {}
        for t in self.turbine_ids:
            turbine_mask = self.aggregate_df.index.get_level_values("asset_id") == t
            turbine_df = self.aggregate_df.loc[turbine_mask]
            df = self.aggregate_df.loc[
                self.availability_mask & self.scada_quality_mask & turbine_mask
            ].dropna(subset=["energy_imputed", "WMETR_HorWdSpd"])

            # Add Monte-Carlo sampled uncertainty to SCADA data
            df["energy_imputed"] = df["energy_imputed"] * self._run.scada_data_fraction

            # Consider wind speed, wind direction, and air density as features
            turbine_model = gam_3param(
                windspeed_col="WMETR_HorWdSpd",
                wind_direction_col="WMETR_HorWdDir",
                air_density_col="WMETR_AirDen",
                power_col="energy_imputed",
                data=df,
            )
            self.aggregate_df.loc[turbine_mask, "expected_energy"] = turbine_model(
                turbine_df["WMETR_HorWdSpd"],
                turbine_df["WMETR_HorWdDir"],
                turbine_df["WMETR_AirDen"],
            )

    @logged_method_call
    def run(self):
        """Run the availability loss calculation."""
        self.calculate_aggregate_dataframe()
        self.estimate_expected_production()

        """
        Determine lost production

        1. Lost production at each time step, per turbine (expected - actual)
        2. Total lost production across the farms
        3. Aggregate to daily/monthly at the plant level?
        """
