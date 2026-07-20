"""Stable executable alias for the frozen legacy entry point, main.py."""

import logging
import time

from main import build_engine, load_topics, parse_args


if __name__ == "__main__":
    args = parse_args()
    engine = build_engine(args)
    logger = logging.getLogger("MESS")
    for index, topic in enumerate(load_topics(args), start=1):
        logger.info("main0 topic %d: %s", index, topic)
        try:
            engine.generate_survey(topic)
        except Exception as exc:
            logger.error("main0 failed for %s: %s", topic, exc, exc_info=True)
            time.sleep(2)
