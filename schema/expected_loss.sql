-- =============================================================
-- Expected Loss Computation — Step 9
-- Credit Risk Transition & Expected Loss Engine
--
-- EL_i = PD_i × LGD_i × EAD_i
--
-- EAD = balance_outstanding (current unpaid principal)
-- LGD = assigned by segment + secured_flag
-- PD  = 12-month probability from P^12 (stored in borrower_pd)
-- =============================================================

-- ── Borrower-level expected loss ─────────────────────────────
DROP VIEW IF EXISTS expected_loss_view;

CREATE VIEW expected_loss_view AS
SELECT
    p.borrower_id,
    p.current_state,
    p.pd_12m                    AS pd,
    p.ead                       AS ead,
    p.segment,

    -- ── LGD rule: assigned by segment and collateral ──────────
    -- More distressed segments + unsecured = higher loss severity
    CASE
        WHEN b.segment = 'prime'      AND b.secured_flag = 1 THEN 0.25
        WHEN b.segment = 'prime'      AND b.secured_flag = 0 THEN 0.35
        WHEN b.segment = 'near-prime' AND b.secured_flag = 1 THEN 0.35
        WHEN b.segment = 'near-prime' AND b.secured_flag = 0 THEN 0.45
        WHEN b.segment = 'subprime'   AND b.secured_flag = 1 THEN 0.50
        WHEN b.segment = 'subprime'   AND b.secured_flag = 0 THEN 0.65
        ELSE 0.45   -- fallback if segment is unexpected
    END AS lgd,

    -- ── EL = PD × LGD × EAD ──────────────────────────────────
    ROUND(
        p.pd_12m
        *
        CASE
            WHEN b.segment = 'prime'      AND b.secured_flag = 1 THEN 0.25
            WHEN b.segment = 'prime'      AND b.secured_flag = 0 THEN 0.35
            WHEN b.segment = 'near-prime' AND b.secured_flag = 1 THEN 0.35
            WHEN b.segment = 'near-prime' AND b.secured_flag = 0 THEN 0.45
            WHEN b.segment = 'subprime'   AND b.secured_flag = 1 THEN 0.50
            WHEN b.segment = 'subprime'   AND b.secured_flag = 0 THEN 0.65
            ELSE 0.45
        END
        *
        p.ead,
    2) AS expected_loss,

    b.secured_flag

FROM borrower_pd p
JOIN borrowers b USING (borrower_id);


-- =============================================================
-- PORTFOLIO SUMMARY QUERIES
-- =============================================================

-- 1. Total portfolio expected loss
-- SELECT
--     COUNT(*)                          AS n_borrowers,
--     ROUND(SUM(ead), 2)               AS total_ead,
--     ROUND(SUM(expected_loss), 2)     AS total_el,
--     ROUND(100.0 * SUM(expected_loss) / SUM(ead), 4) AS el_rate_pct
-- FROM expected_loss_view;

-- 2. Expected loss by risk state
-- SELECT
--     current_state,
--     COUNT(*)                             AS n,
--     ROUND(AVG(pd), 4)                   AS avg_pd,
--     ROUND(AVG(lgd), 4)                  AS avg_lgd,
--     ROUND(AVG(ead), 2)                  AS avg_ead,
--     ROUND(SUM(expected_loss), 2)        AS total_el,
--     ROUND(AVG(expected_loss), 2)        AS avg_el_per_borrower
-- FROM expected_loss_view
-- GROUP BY current_state
-- ORDER BY CASE current_state
--     WHEN 'A' THEN 1 WHEN 'B' THEN 2 WHEN 'C' THEN 3
--     WHEN 'D' THEN 4 WHEN 'Default' THEN 5 END;

-- 3. Expected loss by segment
-- SELECT
--     segment,
--     COUNT(*)                          AS n,
--     ROUND(SUM(ead), 2)               AS total_ead,
--     ROUND(SUM(expected_loss), 2)     AS total_el,
--     ROUND(100.0 * SUM(expected_loss) / SUM(ead), 4) AS el_rate_pct
-- FROM expected_loss_view
-- GROUP BY segment;
