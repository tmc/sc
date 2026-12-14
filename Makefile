.PHONY: test test-lean test-go
test: test-lean test-go
	go test -tags lean ./semantics/v1 -run '^TestLean' -count=1

test-lean:
	lake test
	lake env leanchecker SC TrafficLight Batch FindJoin

test-go:
	go vet ./...
	go test ./...

.PHONY: generate
generate:
	@$(MAKE) -C proto generate
