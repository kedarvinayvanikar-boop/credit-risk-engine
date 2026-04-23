-- =============================================================
-- borrower_states VIEW
-- Credit Risk Transition & Expected Loss Engine — Step 5
--
-- Maps engineered features to one of five credit states:
--   A = Current / Strongest
--   B = Moderate risk
--   C = Weak
--   D = Distressed
--   Default = Failed (absorbing)
--
-- Rules are evaluated TOP TO BOTTOM. SQL CASE WHEN stops at
-- the first matching condition — this is what enforces
-- mutual exclusivity across states.
-- =============================================================

DROP VIEW IF EXISTS borrower_states;

CREATE VIEW borrower_states AS
SELECT
    borrower_id,
    as_of_month,
    segment,
    risk_state AS source_state,      -- original DPD-based label from simulation

    -- ── State assignment (piecewise classification) ──────────────
    -- Order matters. Most severe condition is checked first.
    -- A borrower matching multiple rules gets the FIRST match only.
    CASE
        -- Default: 90+ days past due — absorbing, overrides everything
        WHEN days_past_due >= 90
            THEN 'Default'

        -- D: very high utilization OR persistent missed payments
        WHEN utilization_ratio >= 0.85
          OR missed_payment_count >= 3
            THEN 'D'

        -- C: elevated utilization OR two missed payments
        WHEN utilization_ratio >= 0.65
          OR missed_payment_count = 2
            THEN 'C'

        -- B: moderate stress on any dimension
        WHEN utilization_ratio >= 0.35
          OR debt_to_income_ratio >= 0.30
          OR missed_payment_count = 1
            THEN 'B'

        -- A: none of the above — borrower is healthy
        ELSE 'A'

    END AS credit_state,

    -- ── Numeric index for matrix math later ──────────────────────
    -- Transition matrices need integer row/column positions.
    -- A=0, B=1, C=2, D=3, Default=4 (ordered by severity)
    CASE
        WHEN days_past_due >= 90
            THEN 4
        WHEN utilization_ratio >= 0.85 OR missed_payment_count >= 3
            THEN 3
        WHEN utilization_ratio >= 0.65 OR missed_payment_count = 2
            THEN 2
        WHEN utilization_ratio >= 0.35 OR debt_to_income_ratio >= 0.30
          OR missed_payment_count = 1
            THEN 1
        ELSE 0
    END AS state_index,

    -- Pass-through columns for downstream use
    utilization_ratio,
    debt_to_income_ratio,
    days_past_due,
    missed_payment_count

FROM borrower_features;


-- =============================================================
-- VALIDATION QUERIES
-- =============================================================

-- 1. Every row must have exactly one state (no NULLs, no duplicates)
-- SELECT COUNT(*) AS null_states
-- FROM borrower_states
-- WHERE credit_state IS NULL;

-- 2. State distribution — check it looks reasonable
-- SELECT credit_state, state_index, COUNT(*) AS n,
--        ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM borrower_states), 2) AS pct
-- FROM borrower_states
-- GROUP BY credit_state, state_index
-- ORDER BY state_index;

-- 3. Compare rule-based state vs original DPD-based state
-- Disagreements reveal borrowers whose features place them
-- differently than their raw DPD alone would suggest.
-- SELECT source_state, credit_state, COUNT(*) AS n
-- FROM borrower_states
-- GROUP BY source_state, credit_state
-- ORDER BY source_state, credit_state;
