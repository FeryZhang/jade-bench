# Common JADE-Bench workflows. Override RUN to work on another result set.
RUN    ?= results/reference-x86-1core
TRACKS ?= data/jaad_tracks
PY     ?= python

.PHONY: install test validate analyze verify replay report figures assets reproduce bench smoke

install:            ## package with the measurement, plotting and test extras
	pip install -e ".[all]"

test:               ## unit tests and an end-to-end campaign on a toy detector
	pytest

validate:           ## check a run directory against the JADE log format
	jade validate $(RUN)

verify:             ## recompute the summaries from the released logs and compare
	jade analyze $(RUN) --out runs/verify --boot 0
	$(PY) tools/check_reference.py runs/verify $(RUN)

analyze:            ## perception and application summaries of RUN
	jade analyze $(RUN)

replay:             ## application layer (needs the JAAD track tables)
	jade replay $(RUN) --tracks $(TRACKS)

report:             ## LEADERBOARD.md and the README leaderboard blocks
	jade report $(RUN) --readme README.md

figures:            ## paper figures of RUN
	jade figures $(RUN)

assets:             ## README hero and social preview
	$(PY) tools/make_assets.py $(RUN)

reproduce: analyze replay report figures

smoke:              ## five-minute campaign on a single model (needs KITTI and exported models)
	jade bench --config configs/smoke.yaml --out runs/smoke --limit 60
	jade analyze runs/smoke --no-application

bench:              ## full v1.0 campaign (135 runs, about 50 minutes on one core)
	jade bench --config configs/jade_v1.yaml --out runs/$(shell hostname)
