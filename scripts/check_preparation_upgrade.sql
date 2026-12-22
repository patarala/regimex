-- Run against the installation's schema with intake and workers stopped.
-- An earlier browser might have submitted work outside an imported plan.
-- The old key prefix only identifies candidates for review, never a job to adopt.
SELECT p.preparation_id, p.operation_id AS tracked_operation, s.stage,
       o.operation_id AS unlinked_operation, o.state
FROM regimex_training_preparations p
CROSS JOIN (VALUES ('development', 'generation'), ('final', 'generation'),
                   ('train', 'reference'), ('validation', 'reference'),
                   ('test', 'reference')) AS s(stage, kind)
JOIN regimex_operations o
  ON o.owner_id = p.owner_id AND o.kind = s.kind
 AND starts_with(o.idempotency_key, p.preparation_id::text || ':' || s.stage || ':')
WHERE p.plan->'request' ? 'browser_seeds'
  AND NOT (p.outputs ? s.stage)
  AND o.operation_id <> p.operation_id
  AND o.state IN ('queued', 'running', 'cancel_requested', 'succeeded')
ORDER BY p.preparation_id, p.operation_id, s.stage, o.operation_id;
