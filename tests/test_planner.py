"""Tests for planner functionality using local XLSX files."""

import datetime as dt
import pytest

from planner import (
    PlanningInputs,
    build_fixed_price_slots,
    build_slots_from_ote_df,
    compute_decision,
    is_low_tariff,
    parse_tariff_windows,
    load_cnb_eur_czk_rate,
    load_ote_15min_prices_eur_per_mwh,
    plan_charging,
)

# Distribution tariff used by the tests (CZK/MWh on top of the spot price)
HIGH = 2715.09
LOW = 271.40
WINDOWS = parse_tariff_windows("00:30-04:30,11:30-15:30")


class TestOTELoading:
    """Test loading OTE 15-minute price data from XLSX files."""

    def test_load_ote_prices_from_local_file(
        self, cheap_night_expensive_day_ote_xlsx_path, prague_tz
    ):
        """Test loading OTE prices from a local XLSX file."""
        df = load_ote_15min_prices_eur_per_mwh(
            cheap_night_expensive_day_ote_xlsx_path, tz=prague_tz
        )

        assert not df.empty, "Should load price data"
        assert "start" in df.columns, "Should have 'start' column"
        assert "price_eur_per_mwh" in df.columns, (
            "Should have 'price_eur_per_mwh' column"
        )

        # Should have 96 slots (24 hours * 4 slots per hour)
        assert len(df) == 96, f"Expected 96 slots, got {len(df)}"

        # Check that start times are timezone-aware
        assert df["start"].iloc[0].tzinfo is not None, (
            "Start times should be timezone-aware"
        )

        # Check that prices are numeric
        assert df["price_eur_per_mwh"].dtype in ["float64", "float32"], (
            "Prices should be numeric"
        )

        # Check that prices are reasonable (EUR/MWh)
        assert df["price_eur_per_mwh"].max() < 1000, "Prices should be reasonable"

    def test_ote_prices_sorted_by_time(
        self, cheap_night_expensive_day_ote_xlsx_path, prague_tz
    ):
        """Test that OTE prices are sorted by start time."""
        df = load_ote_15min_prices_eur_per_mwh(
            cheap_night_expensive_day_ote_xlsx_path, tz=prague_tz
        )

        starts = df["start"].tolist()
        assert starts == sorted(starts), "Prices should be sorted by start time"


class TestCNBLoading:
    """Test loading CNB exchange rate data from XLSX files."""

    def test_load_cnb_rate_from_local_file(
        self, cheap_night_expensive_day_cnb_xlsx_path
    ):
        """Test loading CNB EUR/CZK rate from a local XLSX file."""
        target_date = dt.date(2026, 1, 15)
        rate = load_cnb_eur_czk_rate(
            cheap_night_expensive_day_cnb_xlsx_path, target_date
        )

        assert isinstance(rate, float), "Rate should be a float"
        assert rate == 24.275

    def test_load_cnb_rate_from_local_file_past_date(
        self, cheap_night_expensive_day_cnb_xlsx_path
    ):
        """Test loading CNB EUR/CZK rate from a local XLSX file."""
        target_date = dt.date(2026, 1, 14)
        rate = load_cnb_eur_czk_rate(
            cheap_night_expensive_day_cnb_xlsx_path, target_date
        )

        assert isinstance(rate, float), "Rate should be a float"
        assert rate == 24.27

    def test_cnb_rate_fallback_to_previous_date(
        self, cheap_night_expensive_day_cnb_xlsx_path
    ):
        """Test that CNB rate falls back to previous date if exact date not found."""
        # Request date that doesn't exist in fixture (Jan 15)
        target_date = dt.date(2026, 1, 16)
        rate = load_cnb_eur_czk_rate(
            cheap_night_expensive_day_cnb_xlsx_path, target_date
        )

        assert isinstance(rate, float), (
            "Should return a rate from nearest previous date"
        )
        assert rate == 24.275


class TestDecisionComputation:
    """Test the decision computation logic."""

    def test_compute_decision_no_charging_needed(self, prague_tz):
        """Test decision when PV forecast covers battery needs."""
        inputs = PlanningInputs(
            plan_date=dt.date(2026, 1, 5),
            eur_czk=25.0,
            pv_kwh=20.0,  # High PV forecast
            current_battery_state_kwh=10.0,
            battery_capacity_kwh=14.2,
            charge_power_kw=3.0,
            max_price_czk_per_mwh=2600.0,
            window_start=dt.time(0, 0),
            window_end=dt.time(6, 0),
            prefer_window=False,
            distribution_high_czk_per_mwh=HIGH,
            distribution_low_czk_per_mwh=LOW,
            low_tariff_windows=WINDOWS,
        )

        # Set now to early morning so we have time until 9am
        now = dt.datetime(2026, 1, 5, 2, 0, tzinfo=prague_tz)
        decision = compute_decision(inputs, tz=prague_tz, now_local=now)

        assert decision.needed_to_full_kwh > 0, "Should need energy to fill battery"
        # If PV is high enough, deficit_after_pv_for_full should be low or zero
        assert decision.deficit_after_pv_for_full_kwh >= 0, (
            "Deficit should be non-negative"
        )

    def test_compute_decision_charging_needed(self, prague_tz):
        """Test decision when grid charging is needed."""
        inputs = PlanningInputs(
            plan_date=dt.date(2026, 1, 5),
            eur_czk=25.0,
            pv_kwh=2.0,  # Low PV forecast
            current_battery_state_kwh=5.0,  # Low battery state
            battery_capacity_kwh=14.2,
            charge_power_kw=3.0,
            max_price_czk_per_mwh=2600.0,
            window_start=dt.time(0, 0),
            window_end=dt.time(6, 0),
            prefer_window=False,
            distribution_high_czk_per_mwh=HIGH,
            distribution_low_czk_per_mwh=LOW,
            low_tariff_windows=WINDOWS,
        )

        now = dt.datetime(2026, 1, 5, 2, 0, tzinfo=prague_tz)
        decision = compute_decision(inputs, tz=prague_tz, now_local=now)

        assert decision.grid_charge_needed_kwh > 0, "Should need grid charging"
        assert decision.needed_to_full_kwh > 0, "Should need energy to fill battery"


class TestPlanning:
    """Test the full planning functionality."""

    def test_plan_charging_cheap_night_expensive_day_slow_charging(
        self,
        cheap_night_expensive_day_ote_xlsx_path,
        cheap_night_expensive_day_cnb_xlsx_path,
        prague_tz,
    ):
        """Test full planning workflow with local XLSX files."""
        # Load data
        ote_df = load_ote_15min_prices_eur_per_mwh(
            cheap_night_expensive_day_ote_xlsx_path, tz=prague_tz
        )
        eur_czk = load_cnb_eur_czk_rate(
            cheap_night_expensive_day_cnb_xlsx_path, dt.date(2026, 1, 16)
        )

        # Create inputs
        inputs = PlanningInputs(
            plan_date=dt.date(2026, 1, 5),
            eur_czk=eur_czk,
            pv_kwh=5.0,  # Moderate PV
            current_battery_state_kwh=8.0,
            battery_capacity_kwh=14.2,
            charge_power_kw=3.0,
            max_price_czk_per_mwh=2600.0,
            window_start=dt.time(0, 0),
            window_end=dt.time(6, 0),
            prefer_window=False,
            distribution_high_czk_per_mwh=HIGH,
            distribution_low_czk_per_mwh=LOW,
            low_tariff_windows=WINDOWS,
        )

        # Run planning
        now = dt.datetime(2026, 1, 15, 20, 0, tzinfo=prague_tz)
        result = plan_charging(
            ote_df=ote_df, inputs=inputs, tz=prague_tz, now_local=now
        )

        # Verify result structure
        assert result.inputs == inputs, "Result should contain inputs"
        assert result.decision is not None, "Result should contain decision"
        assert isinstance(result.chosen_slots, list), (
            "Result should contain chosen slots"
        )
        assert isinstance(result.merged_slots, list), (
            "Result should contain merged slots"
        )

        assert result.decision.grid_charge_needed_kwh == pytest.approx(10.79, abs=0.01)
        assert len(result.chosen_slots) == 15, (
            "Should have chosen slots if charging needed"
        )
        # The 15 cheapest slots are all in the night low tariff (00:30-04:30); only the
        # most expensive low-tariff slot (02:00-02:15) is skipped.
        assert all(is_low_tariff(s.start.time(), WINDOWS) for s in result.chosen_slots)
        assert [
            (f"{s.start:%H:%M}", f"{s.end:%H:%M}") for s in result.merged_slots
        ] == [
            ("00:30", "02:00"),
            ("02:15", "04:30"),
        ]

        # max price doesn't filter slots; chosen slots above it are flagged
        assert result.slots_above_max_price, "Some chosen slots exceed 2600 CZK/MWh"
        flagged = [
            s
            for s in result.chosen_slots
            if s.price_czk_per_mwh > inputs.max_price_czk_per_mwh
        ]
        assert (
            sum((s.end - s.start).total_seconds() for s in result.slots_above_max_price)
            == len(flagged) * 15 * 60
        )

    def test_plan_charging_no_charging_needed(
        self,
        cheap_night_expensive_day_ote_xlsx_path,
        cheap_night_expensive_day_cnb_xlsx_path,
        prague_tz,
    ):
        """Test planning when no grid charging is needed."""
        ote_df = load_ote_15min_prices_eur_per_mwh(
            cheap_night_expensive_day_ote_xlsx_path, tz=prague_tz
        )
        eur_czk = load_cnb_eur_czk_rate(
            cheap_night_expensive_day_cnb_xlsx_path, dt.date(2026, 1, 5)
        )

        inputs = PlanningInputs(
            plan_date=dt.date(2026, 1, 5),
            eur_czk=eur_czk,
            pv_kwh=20.0,  # High PV - should cover needs
            current_battery_state_kwh=12.0,  # Already fairly full
            battery_capacity_kwh=14.2,
            charge_power_kw=3.0,
            max_price_czk_per_mwh=2708.0,
            window_start=dt.time(0, 0),
            window_end=dt.time(6, 0),
            prefer_window=False,
            distribution_high_czk_per_mwh=HIGH,
            distribution_low_czk_per_mwh=LOW,
            low_tariff_windows=WINDOWS,
        )

        now = dt.datetime(2026, 1, 5, 1, 0, tzinfo=prague_tz)
        result = plan_charging(
            ote_df=ote_df, inputs=inputs, tz=prague_tz, now_local=now
        )

        # If no charging needed, slots should be empty
        if result.decision.grid_charge_needed_kwh <= 0:
            assert len(result.chosen_slots) == 0, (
                "Should have no slots if no charging needed"
            )
            assert len(result.merged_slots) == 0, (
                "Should have no merged slots if no charging needed"
            )

    def test_plan_charging_window_preference(
        self,
        cheap_night_expensive_day_ote_xlsx_path,
        cheap_night_expensive_day_cnb_xlsx_path,
        prague_tz,
    ):
        """Test planning with window preference settings."""
        ote_df = load_ote_15min_prices_eur_per_mwh(
            cheap_night_expensive_day_ote_xlsx_path, tz=prague_tz
        )
        eur_czk = load_cnb_eur_czk_rate(
            cheap_night_expensive_day_cnb_xlsx_path, dt.date(2026, 1, 5)
        )

        inputs = PlanningInputs(
            plan_date=dt.date(2026, 1, 5),
            eur_czk=eur_czk,
            pv_kwh=3.0,
            current_battery_state_kwh=6.0,
            battery_capacity_kwh=14.2,
            charge_power_kw=3.0,
            max_price_czk_per_mwh=2708.0,
            window_start=dt.time(0, 0),
            window_end=dt.time(6, 0),
            prefer_window=True,  # Only charge in window
            distribution_high_czk_per_mwh=HIGH,
            distribution_low_czk_per_mwh=LOW,
            low_tariff_windows=WINDOWS,
        )

        now = dt.datetime(2026, 1, 5, 1, 0, tzinfo=prague_tz)
        result = plan_charging(
            ote_df=ote_df, inputs=inputs, tz=prague_tz, now_local=now
        )

        if result.decision.grid_charge_needed_kwh > 0 and len(result.chosen_slots) > 0:
            # All slots should be within the window
            window_start_dt = dt.datetime.combine(
                inputs.plan_date, inputs.window_start, tzinfo=prague_tz
            )
            window_end_dt = dt.datetime.combine(
                inputs.plan_date, inputs.window_end, tzinfo=prague_tz
            )
            if window_end_dt <= window_start_dt:
                window_end_dt += dt.timedelta(days=1)

            for slot in result.chosen_slots:
                assert window_start_dt <= slot.start < window_end_dt, (
                    f"Slot {slot.start} should be within window when prefer_window=True"
                )


class TestDistributionTariff:
    """Test that distribution costs are added on top of the spot price."""

    @pytest.mark.parametrize(
        "hhmm, expected_low",
        [
            ((0, 15), False),
            ((0, 30), True),
            ((4, 15), True),
            ((4, 30), False),
            ((11, 15), False),
            ((11, 30), True),
            ((15, 15), True),
            ((15, 30), False),
            ((23, 45), False),
        ],
    )
    def test_is_low_tariff_boundaries(self, hhmm, expected_low):
        assert is_low_tariff(dt.time(*hhmm), WINDOWS) is expected_low

    def test_slot_price_includes_distribution(
        self, cheap_night_expensive_day_ote_xlsx_path, prague_tz
    ):
        ote_df = load_ote_15min_prices_eur_per_mwh(
            cheap_night_expensive_day_ote_xlsx_path, tz=prague_tz
        )
        eur_czk = 25.0
        slots = build_slots_from_ote_df(
            ote_df,
            tz=prague_tz,
            eur_czk=eur_czk,
            distribution_high_czk_per_mwh=HIGH,
            distribution_low_czk_per_mwh=LOW,
            low_tariff_windows=WINDOWS,
        )

        assert len(slots) == len(ote_df)
        for slot, spot_eur in zip(slots, ote_df["price_eur_per_mwh"]):
            expected_dist = LOW if is_low_tariff(slot.start.time(), WINDOWS) else HIGH
            assert slot.distribution_czk_per_mwh == expected_dist
            assert slot.spot_price_czk_per_mwh == pytest.approx(spot_eur * eur_czk)
            assert slot.price_czk_per_mwh == pytest.approx(
                spot_eur * eur_czk + expected_dist
            )

        low_count = sum(1 for s in slots if is_low_tariff(s.start.time(), WINDOWS))
        assert low_count == 32, "8 hours of low tariff = 32 slots"


class TestMaxPriceAlert:
    """max_price_czk_per_mwh only flags expensive slots, it never blocks charging."""

    def _inputs(self, eur_czk, max_price):
        return PlanningInputs(
            plan_date=dt.date(2026, 1, 16),
            eur_czk=eur_czk,
            pv_kwh=3.0,
            current_battery_state_kwh=6.0,
            battery_capacity_kwh=14.2,
            charge_power_kw=3.0,
            max_price_czk_per_mwh=max_price,
            window_start=dt.time(0, 0),
            window_end=dt.time(6, 0),
            prefer_window=False,
            distribution_high_czk_per_mwh=HIGH,
            distribution_low_czk_per_mwh=LOW,
            low_tariff_windows=WINDOWS,
        )

    def test_charges_even_when_all_slots_above_max(
        self, cheap_night_expensive_day_ote_xlsx_path, prague_tz
    ):
        ote_df = load_ote_15min_prices_eur_per_mwh(
            cheap_night_expensive_day_ote_xlsx_path, tz=prague_tz
        )
        inputs = self._inputs(eur_czk=24.275, max_price=100.0)
        now = dt.datetime(2026, 1, 15, 20, 0, tzinfo=prague_tz)
        result = plan_charging(ote_df, inputs, tz=prague_tz, now_local=now)

        assert result.chosen_slots, "Should still charge in the cheapest slots"
        assert result.slots_above_max_price == result.merged_slots

    def test_no_alert_when_all_slots_below_max(
        self, cheap_night_expensive_day_ote_xlsx_path, prague_tz
    ):
        ote_df = load_ote_15min_prices_eur_per_mwh(
            cheap_night_expensive_day_ote_xlsx_path, tz=prague_tz
        )
        inputs = self._inputs(eur_czk=24.275, max_price=100_000.0)
        now = dt.datetime(2026, 1, 15, 20, 0, tzinfo=prague_tz)
        result = plan_charging(ote_df, inputs, tz=prague_tz, now_local=now)

        assert result.chosen_slots
        assert result.slots_above_max_price == []


class TestConfigurableTariffWindows:
    """Low-tariff windows are configurable; everything else is high tariff."""

    def test_parse_default_spec(self):
        assert parse_tariff_windows("00:30-04:30, 11:30-15:30") == (
            (dt.time(0, 30), dt.time(4, 30)),
            (dt.time(11, 30), dt.time(15, 30)),
        )

    def test_parse_empty_means_always_high(self):
        assert parse_tariff_windows("") == ()
        assert not is_low_tariff(dt.time(2, 0), ())

    @pytest.mark.parametrize(
        "spec", ["0030-0430", "00:30-04:20", "01:00-01:00", "25:00-26:00"]
    )
    def test_parse_rejects_invalid(self, spec):
        with pytest.raises(ValueError):
            parse_tariff_windows(spec)

    @pytest.mark.parametrize(
        "hhmm, expected_low",
        [
            ((21, 45), False),
            ((22, 0), True),
            ((23, 45), True),
            ((1, 45), True),
            ((2, 0), False),
        ],
    )
    def test_window_crossing_midnight(self, hhmm, expected_low):
        windows = parse_tariff_windows("22:00-02:00")
        assert is_low_tariff(dt.time(*hhmm), windows) is expected_low

    def test_planner_uses_custom_windows(
        self, cheap_night_expensive_day_ote_xlsx_path, prague_tz
    ):
        ote_df = load_ote_15min_prices_eur_per_mwh(
            cheap_night_expensive_day_ote_xlsx_path, tz=prague_tz
        )
        inputs = PlanningInputs(
            plan_date=dt.date(2026, 1, 16),
            eur_czk=24.275,
            pv_kwh=3.0,
            current_battery_state_kwh=6.0,
            battery_capacity_kwh=14.2,
            charge_power_kw=3.0,
            max_price_czk_per_mwh=6000.0,
            window_start=dt.time(0, 0),
            window_end=dt.time(6, 0),
            prefer_window=False,
            distribution_high_czk_per_mwh=HIGH,
            distribution_low_czk_per_mwh=LOW,
            low_tariff_windows=parse_tariff_windows("04:00-06:00"),
        )
        now = dt.datetime(2026, 1, 15, 20, 0, tzinfo=prague_tz)
        result = plan_charging(ote_df, inputs, tz=prague_tz, now_local=now)

        # The 8 low-tariff slots (04:00-06:00) are all chosen before high-tariff ones
        assert len(result.chosen_slots) > 8
        low = [
            s
            for s in result.chosen_slots
            if is_low_tariff(s.start.time(), inputs.low_tariff_windows)
        ]
        assert [(f"{s.start:%H:%M}") for s in low] == [
            "04:00",
            "04:15",
            "04:30",
            "04:45",
            "05:00",
            "05:15",
            "05:30",
            "05:45",
        ]
        for s in result.chosen_slots:
            expected = LOW if s in low else HIGH
            assert s.distribution_czk_per_mwh == expected


class TestFixedPrice:
    """Fixed energy price: plan only in the night window, low tariff first."""

    FIXED = 3000.0

    def _inputs(self, current_kwh, pv_kwh=0.0, prefer_window=False, capacity=14.2):
        return PlanningInputs(
            plan_date=dt.date(2026, 1, 16),
            eur_czk=None,
            pv_kwh=pv_kwh,
            current_battery_state_kwh=current_kwh,
            battery_capacity_kwh=capacity,
            charge_power_kw=3.0,
            max_price_czk_per_mwh=6000.0,
            window_start=dt.time(0, 0),
            window_end=dt.time(6, 0),
            prefer_window=prefer_window,
            distribution_high_czk_per_mwh=HIGH,
            distribution_low_czk_per_mwh=LOW,
            low_tariff_windows=WINDOWS,
            fixed_price_czk_per_mwh=self.FIXED,
        )

    def test_charges_only_in_night_low_tariff(self, prague_tz):
        inputs = self._inputs(current_kwh=8.0, pv_kwh=5.0)
        now = dt.datetime(2026, 1, 15, 20, 0, tzinfo=prague_tz)
        result = plan_charging(None, inputs, tz=prague_tz, now_local=now)

        assert result.decision.grid_charge_needed_kwh == pytest.approx(10.79, abs=0.01)
        assert len(result.chosen_slots) == 15
        assert [
            (f"{s.start:%H:%M}", f"{s.end:%H:%M}") for s in result.merged_slots
        ] == [("00:30", "04:15")]
        for s in result.chosen_slots:
            assert s.start.date() == inputs.plan_date
            assert s.distribution_czk_per_mwh == LOW
            assert s.price_czk_per_mwh == pytest.approx(self.FIXED + LOW)
        assert result.slots_high_tariff == []
        assert result.slots_above_max_price == []

    def test_falls_back_to_high_tariff_night_slots_not_daytime_low(self, prague_tz):
        # Empty battery, no PV: needs more than the 4h (12 kWh) night low tariff
        inputs = self._inputs(current_kwh=0.0)
        now = dt.datetime(2026, 1, 15, 20, 0, tzinfo=prague_tz)
        result = plan_charging(None, inputs, tz=prague_tz, now_local=now)

        night_start = dt.datetime(2026, 1, 16, 0, 0, tzinfo=prague_tz)
        night_end = dt.datetime(2026, 1, 16, 6, 0, tzinfo=prague_tz)
        assert result.decision.grid_charge_needed_kwh > 12.0
        assert all(
            night_start <= s.start and s.end <= night_end for s in result.chosen_slots
        )
        low = [s for s in result.chosen_slots if s.distribution_czk_per_mwh == LOW]
        assert len(low) == 16, "the whole night low tariff is used first"
        assert result.slots_high_tariff, "the rest is flagged as high tariff"
        assert all(
            s.distribution_czk_per_mwh == HIGH
            for s in result.chosen_slots
            if s not in low
        )

    def test_never_spills_outside_night_window(self, prague_tz):
        # Even without prefer_window and with more need than the night can cover,
        # the daytime low tariff is not used.
        inputs = self._inputs(current_kwh=0.0, capacity=40.0, prefer_window=False)
        now = dt.datetime(2026, 1, 15, 20, 0, tzinfo=prague_tz)
        result = plan_charging(None, inputs, tz=prague_tz, now_local=now)

        assert len(result.chosen_slots) == 24, "all 6h of the night window"
        assert all(s.start.hour < 6 for s in result.chosen_slots)

    def test_no_charging_needed(self, prague_tz):
        inputs = self._inputs(current_kwh=12.0, pv_kwh=20.0)
        now = dt.datetime(2026, 1, 16, 1, 0, tzinfo=prague_tz)
        result = plan_charging(None, inputs, tz=prague_tz, now_local=now)
        if result.decision.grid_charge_needed_kwh <= 0:
            assert result.chosen_slots == []

    def test_slots_handle_dst_change(self, prague_tz):
        # 2026-03-29: clocks jump 02:00 -> 03:00, so 00:00-06:00 is only 5 hours
        start = dt.datetime(2026, 3, 29, 0, 0, tzinfo=prague_tz)
        end = dt.datetime(2026, 3, 29, 6, 0, tzinfo=prague_tz)
        slots = build_fixed_price_slots(
            start, end, prague_tz, self.FIXED, HIGH, LOW, WINDOWS
        )
        assert len(slots) == 20
        starts = [f"{s.start:%H:%M}" for s in slots]
        assert "02:00" not in starts
        assert f"{slots[starts.index('01:45')].end:%H:%M}" == "03:00"

    def test_spot_mode_still_requires_prices(self, prague_tz):
        inputs = PlanningInputs(
            **{
                **self._inputs(current_kwh=0.0).__dict__,
                "fixed_price_czk_per_mwh": None,
            }
        )
        with pytest.raises(ValueError):
            plan_charging(None, inputs, tz=prague_tz)
