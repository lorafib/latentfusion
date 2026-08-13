import math
import os
import signal
import subprocess
import sys
import itertools
from pprint import pprint

def CreateCombinations( test_groups):
    product_list = list(itertools.product(*test_groups))
    # pprint(product_list)

    output = []

    for args in product_list:
        output.append(list(args))
    return output

