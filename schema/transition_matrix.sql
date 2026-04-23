-- =============================================================
-- Transition Matrix Estimation — Step 7
-- Credit Risk Transition & Expected Loss Engine
--
-- Converts raw (from_state, to_state) pairs into a
-- row-stochastic probability matrix using:
--   p_hat(a→b) = N(a→b) / sum_j N(a→j)
-- =============================================================

-- ── Step 1: Count all (from, to) pairs ──────────────────────
WITH transition_counts AS (
    SELECT
        from_state,
        to_state,
        from_index,
        to_index,
        COUNT(*) AS n_transitions
    FROM borrower_transitions
    GROUP BY from_state, to_state, from_index, to_index
),

-- ── Step 2: Row totals — how many transitions left each state
row_totals AS (
    SELECT
        from_state,
        SUM(n_transitions) AS n_from_total
    FROM transition_counts
    GROUP BY from_state
),

-- ── Step 3: Divide counts by row total → probability ─────────
probabilities AS (
    SELECT
        tc.from_state,
        tc.to_state,
        tc.from_index,
        tc.to_index,
        tc.n_transitions,
        rt.n_from_total,
        ROUND(
            CAST(tc.n_transitions AS REAL) / rt.n_from_total,
        6) AS transition_prob
    FROM transition_counts tc
    JOIN row_totals rt USING (from_state)
)

-- ── Step 4: Final output — one row per (from, to) pair ───────
SELECT
    from_index,
    from_state,
    to_index,
    to_state,
    n_transitions,
    n_from_total,
    transition_prob,
    -- Row-sum check: summing transition_prob over all to-states
    -- for a given from-state should equal exactly 1.0
    ROUND(SUM(transition_prob) OVER (PARTITION BY from_state), 6) AS row_sum_check
FROM probabilities
ORDER BY from_index, to_index;


-- =============================================================
-- PIVOT VIEW — human-readable 5×5 matrix format
-- SQLite doesn't have a native PIVOT, so we use CASE WHEN
-- to manually place each to-state into its own column.
-- =============================================================
DROP VIEW IF EXISTS transition_matrix_view;

CREATE VIEW transition_matrix_view AS
WITH counts AS (
    SELECT from_state, from_index, to_state,
           COUNT(*) AS n
    FROM borrower_transitions
    GROUP BY from_state, from_index, to_state
),
totals AS (
    SELECT from_state, SUM(n) AS total
    FROM counts GROUP BY from_state
),
probs AS (
    SELECT c.from_state, c.from_index,
           CAST(c.n AS REAL) / t.total AS prob,
           c.to_state
    FROM counts c JOIN totals t USING (from_state)
)
SELECT
    from_index,
    from_state,
    ROUND(MAX(CASE WHEN to_state = 'A'       THEN prob ELSE 0 END), 4) AS p_to_A,
    ROUND(MAX(CASE WHEN to_state = 'B'       THEN prob ELSE 0 END), 4) AS p_to_B,
    ROUND(MAX(CASE WHEN to_state = 'C'       THEN prob ELSE 0 END), 4) AS p_to_C,
    ROUND(MAX(CASE WHEN to_state = 'D'       THEN prob ELSE 0 END), 4) AS p_to_D,
    ROUND(MAX(CASE WHEN to_state = 'Default' THEN prob ELSE 0 END), 4) AS p_to_Default,
    COUNT(DISTINCT to_state) AS n_destination_states
FROM probs
GROUP BY from_state, from_index
ORDER BY from_index;

-- Run this to see the pivot:
-- SELECT * FROM transition_matrix_view;
