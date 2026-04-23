-- =============================================================
-- borrower_transitions VIEW
-- Credit Risk Transition & Expected Loss Engine — Step 6
--
-- Pairs each borrower-month with the next borrower-month to
-- produce (from_state, to_state) transition observations.
--
-- Key SQL concept: LEAD() window function
--   LEAD(col) OVER (PARTITION BY borrower_id ORDER BY as_of_month)
--   → returns the value of col from the NEXT row within the
--     same borrower_id group, ordered by month.
--   → returns NULL for the last row of each borrower (no next row).
-- =============================================================

DROP VIEW IF EXISTS borrower_transitions;

CREATE VIEW borrower_transitions AS
WITH
-- Step 1: For each borrower-month, look ahead to the next month
-- using LEAD(). This creates candidate transition pairs.
ranked AS (
    SELECT
        borrower_id,
        as_of_month                                          AS from_month,
        credit_state                                         AS from_state,
        state_index                                          AS from_index,
        segment,

        -- LEAD looks one row ahead within the same borrower,
        -- ordered chronologically
        LEAD(as_of_month)   OVER w                          AS to_month,
        LEAD(credit_state)  OVER w                          AS to_state,
        LEAD(state_index)   OVER w                          AS to_index

    FROM borrower_states
    WINDOW w AS (PARTITION BY borrower_id ORDER BY as_of_month)
)

-- Step 2: Keep only valid transitions
-- Drop NULLs (last row of each borrower has no successor)
-- Drop gap transitions (to_month must be exactly 1 month after from_month)
SELECT
    borrower_id,
    from_month,
    to_month,
    from_state,
    to_state,
    from_index,
    to_index,
    segment
FROM ranked
WHERE
    -- Remove the terminal row of each borrower (no next state)
    to_state IS NOT NULL

    -- Remove gaps: date(from_month, '+1 month') must equal to_month
    -- This guards against missing months in real data
    AND date(from_month, '+1 month') = to_month;


-- =============================================================
-- VALIDATION QUERIES
-- =============================================================

-- 1. Total transitions (should be n_borrowers × (n_months - 1))
-- SELECT COUNT(*) FROM borrower_transitions;

-- 2. Default is absorbing — this must return 0
-- SELECT COUNT(*) AS default_escapes
-- FROM borrower_transitions
-- WHERE from_state = 'Default' AND to_state != 'Default';

-- 3. All 25 possible (from, to) state pairs with counts
-- SELECT from_state, to_state, COUNT(*) AS n
-- FROM borrower_transitions
-- GROUP BY from_state, to_state
-- ORDER BY from_state, to_state;

-- 4. Spot-check one borrower's full transition history
-- SELECT from_month, to_month, from_state, to_state
-- FROM borrower_transitions
-- WHERE borrower_id = 2
-- ORDER BY from_month;
