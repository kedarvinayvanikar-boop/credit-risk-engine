-- =============================================================
-- borrower_features VIEW
-- Credit Risk Transition & Expected Loss Engine — Step 4
--
-- A view computes values on the fly from the underlying tables.
-- No data is duplicated. Querying this view always reflects the
-- current state of borrowers and borrower_monthly_metrics.
-- =============================================================

DROP VIEW IF EXISTS borrower_features;

CREATE VIEW borrower_features AS
SELECT
    m.borrower_id,
    m.as_of_month,

    -- ── Utilization ratio ───────────────────────────────────────
    -- balance_outstanding / credit_limit
    -- NULLIF(credit_limit, 0) returns NULL if credit_limit = 0,
    -- which makes the whole division NULL instead of crashing.
    -- ROUND(..., 4) keeps 4 decimal places (e.g. 0.7312 = 73.12%)
    ROUND(
        m.balance_outstanding / NULLIF(b.credit_limit, 0),
    4) AS utilization_ratio,

    -- ── Debt-to-income ratio ────────────────────────────────────
    -- scheduled_payment / income_monthly
    -- Same NULLIF pattern guards against zero income.
    -- A DTI of 0.43 means 43% of income goes to debt payments.
    ROUND(
        m.scheduled_payment / NULLIF(m.income_monthly, 0),
    4) AS debt_to_income_ratio,

    -- ── Delinquency flag ────────────────────────────────────────
    -- 1 = borrower is currently late by any amount
    -- 0 = borrower is fully current
    -- CASE WHEN is SQL's if/else construct
    CASE
        WHEN m.days_past_due > 0 THEN 1
        ELSE 0
    END AS delinquency_flag,

    -- ── Repeat missed-payment flag ──────────────────────────────
    -- 1 = borrower has missed 2 or more payments (a pattern)
    -- 0 = zero or one missed payment (could be a one-time slip)
    CASE
        WHEN m.missed_payment_count >= 2 THEN 1
        ELSE 0
    END AS repeat_missed_flag,

    -- ── Pass-through columns useful for downstream analysis ─────
    m.days_past_due,
    m.missed_payment_count,
    m.risk_state,
    m.balance_outstanding,
    m.income_monthly,
    b.segment

FROM borrower_monthly_metrics m
JOIN borrowers b USING (borrower_id);


-- =============================================================
-- VALIDATION QUERIES — run these after creating the view
-- =============================================================

-- 1. Preview the first 10 rows
-- SELECT * FROM borrower_features LIMIT 10;

-- 2. Check for NULL utilization (indicates credit_limit = 0 in source)
-- SELECT COUNT(*) AS null_utilization
-- FROM borrower_features
-- WHERE utilization_ratio IS NULL;

-- 3. Check for NULL DTI (indicates income_monthly = 0 in source)
-- SELECT COUNT(*) AS null_dti
-- FROM borrower_features
-- WHERE debt_to_income_ratio IS NULL;

-- 4. Flag any economically impossible values
-- Utilization > 1.05 means significantly over the credit limit (unusual but possible)
-- DTI > 1.0 means debt payments exceed income (severe stress)
-- SELECT
--     COUNT(CASE WHEN utilization_ratio > 1.05 THEN 1 END) AS over_limit_count,
--     COUNT(CASE WHEN debt_to_income_ratio > 1.0  THEN 1 END) AS dti_over_100pct
-- FROM borrower_features;

-- 5. Summary statistics by state
-- SELECT
--     risk_state,
--     COUNT(*)                              AS n_rows,
--     ROUND(AVG(utilization_ratio), 3)      AS avg_utilization,
--     ROUND(AVG(debt_to_income_ratio), 3)   AS avg_dti,
--     ROUND(AVG(delinquency_flag), 3)       AS pct_delinquent,
--     ROUND(AVG(repeat_missed_flag), 3)     AS pct_repeat_missed
-- FROM borrower_features
-- GROUP BY risk_state
-- ORDER BY CASE risk_state
--     WHEN 'A' THEN 1 WHEN 'B' THEN 2 WHEN 'C' THEN 3
--     WHEN 'D' THEN 4 WHEN 'Default' THEN 5 END;
