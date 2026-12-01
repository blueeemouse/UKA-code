"""I11 without community-report retrieval, retaining all other section budgets."""
from scripts.graphrag_i11 import DirectRecordContext


class NoSummaryDirectRecordContext(DirectRecordContext):
    def _build_community_context(self, selected_entities, **kwargs):
        self._check_seeds(selected_entities)
        self.audit['community_report_retrieval'] = False
        # Keep community_prop unchanged: its reserved tokens are NOT reassigned
        # to entity/relationship packing or source text retrieval.
        return '', {}
