import configparser
import os

_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.cfg")

CONFIG = configparser.ConfigParser()
CONFIG.read(_CONFIG_PATH)
