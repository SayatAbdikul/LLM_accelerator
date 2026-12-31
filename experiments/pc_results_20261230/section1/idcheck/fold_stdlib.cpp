// Reproduce the first 20 digits of torch's ".data/serialization_id" with the C++ standard library in use:
// fold hash_combine(seed, std::hash<std::string>(name)) over the iteration order of an
// std::unordered_set<std::string> filled in record write order (PyTorchStreamWriter::writeSerializationId).
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <unordered_set>
static inline size_t hash_combine(size_t seed, size_t value) {
    return seed ^ (value + 0x9e3779b9 + (seed << 6u) + (seed >> 2u));
}
int main() {
    std::unordered_set<std::string> files_written;
    std::string line;
    while (std::getline(std::cin, line)) files_written.insert(line);
    uint64_t combined = 0;
    for (const std::string& name : files_written) combined = hash_combine(combined, std::hash<std::string>{}(name));
    std::printf("%020llu\n", (unsigned long long)combined);
    return 0;
}
