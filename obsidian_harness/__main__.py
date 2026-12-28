import asyncio

from obsidian_harness.composition import create_cli


async def main() -> int:
    cli, connection = await create_cli()
    try:
        return await cli.run()
    finally:
        await connection.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
