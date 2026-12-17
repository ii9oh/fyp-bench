// llama_server() has C++ linkage; Swift can only call C symbols, so re-export it.
int llama_server(int argc, char ** argv);

extern "C" int fyp_llama_server(int argc, char ** argv) {
    return llama_server(argc, argv);
}
