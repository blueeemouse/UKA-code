"""Initialize Graphiti's Neo4j indexes once before parallel workers start."""

from __future__ import annotations

import argparse
import asyncio


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uri", default="bolt://localhost:7743")
    parser.add_argument("--database", default="neo4j")
    parser.add_argument("--user", default="neo4j")
    parser.add_argument("--password", default="neo4jneo4j")
    args = parser.parse_args()

    from graphiti_core.driver.neo4j_driver import Neo4jDriver

    # Construct outside a running event loop so Neo4jDriver's automatic
    # background schema task is not scheduled. This command is the one owner
    # of schema initialization; parallel workers only use the ready schema.
    driver = Neo4jDriver(args.uri, args.user, args.password, database=args.database)

    async def initialize() -> None:
        await driver.health_check()
        await driver.build_indices_and_constraints()
        await driver.close()

    asyncio.run(initialize())
    print(f"Initialized Graphiti Neo4j schema: {args.uri}/{args.database}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
