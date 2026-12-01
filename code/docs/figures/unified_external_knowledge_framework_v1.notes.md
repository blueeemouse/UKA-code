# Unified external knowledge framework — figure v1

Generated with the built-in imagegen tool. The reference GraphRAG image informed the use of process regions and illustrated modules; this is a new two-layer framework illustration.

## Files

- Figure: `unified_external_knowledge_framework_v1.png`
- Initial prompt: `unified_external_knowledge_framework_v1.prompt.txt`
- Final style-edit prompt: `unified_external_knowledge_framework_v1.edit-prompt.txt`

## Suggested caption

Overview of the unified external knowledge framework. Layer 1 constructs records, reconciles them with previous knowledge through maintenance, and organizes the retained records into a knowledge snapshot. Layer 2 reads the selected snapshot and performs query processing, retrieval, evidence processing, and generation. The execution policy schedules these operations and may use feedback to continue or stop. In the illustrated reference flow, persistent updates occur during ingestion, while each query reads a frozen snapshot.

## Scope

Construction and organization are distinct K1 choices. Maintenance is K2. The green loop represents previous records used for persistent maintenance; the purple dashed loop represents query-time control. Generated answers are not automatically written back to persistent memory. This figure depicts the reference flow, not every possible execution order or system configuration.

This is a raster illustration draft, saved in the workspace. It has not replaced the existing paper figure or been uploaded to Overleaf.
