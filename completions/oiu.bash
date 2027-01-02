# Generated from Commands and Configuration; verified by OIUCoreTests.

_oiu() {
    local cur prev
    cur="${COMP_WORDS[COMP_CWORD]}"
    if [[ ${COMP_CWORD} -eq 1 ]]; then
        COMPREPLY=( $(compgen -W "bench cache calibrate doctor env help install load logs models reload remote serve settings status uninstall unload --version --help" -- "${cur}") )
        return
    fi
    case "${COMP_WORDS[1]}" in
        serve|install)
            COMPREPLY=( $(compgen -W "--config
--cache-directory
--context-window
--disk-cache
--disk-cache-encryption
--drafting
--embedding-storage
--exit-after
--expert-memory
--http-api-key-file
--http-insecure-address
--http-port
--keep-warm
--keep-warm-on-battery
--kv-bits
--max-output-tokens
--memory-cache
--memory-guard
--model
--model-id
--models-directory
--mtp-drafts
--prefill-bits
--prefill-step-size
--preload
--prompt-kernels
--queue-size
--record-requests
--snapshot-interval
--socket
--temperature
--tls-address
--tls-api-key-file
--tls-bonjour
--tls-certificate
--tls-key
--tls-port
--unload-after
--wire-memory" -- "${cur}") )
            ;;
        unload)
            COMPREPLY=( $(compgen -W "--timeout --weights-only --if-idle --config --json" -- "${cur}") )
            ;;
        load)
            COMPREPLY=( $(compgen -W "--config --json" -- "${cur}") )
            ;;
        bench)
            COMPREPLY=( $(compgen -W "--prompt-tokens --output-tokens --runs --config --json" -- "${cur}") )
            ;;
        status)
            COMPREPLY=( $(compgen -W "--watch --interval --config --json" -- "${cur}") )
            ;;
    esac
}

complete -F _oiu oiu
