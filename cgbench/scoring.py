"""Completion and success reporting; byte targets are instruction metadata."""


def score_result(result, record, level):
    result.setdefault('difficulty',record.get('difficulty','unknown'))
    if record.get('arc_task_id') is not None:result.setdefault('arc_task_id',record['arc_task_id'])
    completed=result.get('completion_status','completed' if result.get('status')=='ok' else 'incomplete')=='completed'
    result.update(target_level=level,target_bytes=record.get('target_'+level),
                  success=bool(completed and result.get('passed')))
    return result


def summarize(rows):
    def completed(r):
        return r.get('completion_status','completed' if r.get('status')=='ok' else 'incomplete')=='completed'
    successful=sum(completed(r) and bool(r.get('passed')) for r in rows)
    n_completed=sum(completed(r) for r in rows)
    not_started=sum(r.get('completion_status')=='not_started' for r in rows)
    return {'definition':'normal completion and a collected candidate accepted by the authoritative judge; no byte target threshold',
            'total':len(rows),'completed':n_completed,'successful':successful,
            'completed_without_valid_solution':n_completed-successful,
            'not_started':not_started,'incomplete':len(rows)-n_completed-not_started,
            'success_rate':successful/len(rows) if rows else None,
            'denominator':'all planned trial results, including incomplete and not-started trials'}
