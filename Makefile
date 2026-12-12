.PHONY: generate
generate:
	@$(MAKE) -C proto generate

.PHONY: test
test:
	go vet ./...
	go test ./...
