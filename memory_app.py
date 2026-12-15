import argparse
import asyncio

from nbo import memory


async def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("load")
    ask = commands.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--account", default="")
    args = parser.parse_args()
    if args.command == "load":
        await memory.load_all(refresh=True)
    else:
        for hit in await memory.recall_context(args.account, args.question):
            print(f"[{hit['dataset']}] {hit['text']}")


if __name__ == "__main__":
    asyncio.run(main())
