PYTHONPATH := src
PYTHON := python3

.PHONY: test demo bench fault-replay serve

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

demo:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m railsea_lcl_rank.cli demo

bench:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m railsea_lcl_rank.cli bench --items 1000 --batch-size 32

fault-replay:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m railsea_lcl_rank.cli fault-replay

serve:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m railsea_lcl_rank.cli serve --host 0.0.0.0 --port 18377
