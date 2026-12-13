FROM ubuntu:24.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends g++ && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY native/memory-fabric/ native/memory-fabric/
COPY native/peer-dma/ native/peer-dma/
COPY native/linux-fabric-pager/ native/linux-fabric-pager/
COPY native/docker-fabric/ native/docker-fabric/
RUN g++ -std=c++20 -O2 -Wall -Wextra -Werror native/docker-fabric/assembly-check.cpp -o /tmp/assembly-check && /tmp/assembly-check
RUN g++ -std=c++20 -O2 -pthread -Wall -Wextra -Werror native/docker-fabric/resident-version-check.cpp -o /tmp/resident-version-check && /tmp/resident-version-check
RUN g++ -std=c++20 -O3 -pthread -Wall -Wextra -Werror native/docker-fabric/fabric-run.cpp -ldl -o /tmp/fabric-run && /tmp/fabric-run --validate native/docker-fabric/smoke.rfa && /tmp/fabric-run --validate native/docker-fabric/tensor.rfa

RUN g++ -std=c++20 -O2 -Wall -Wextra -Werror native/docker-fabric/fabric-submit.cpp -o /tmp/fabric-submit
RUN /tmp/fabric-run --ram native/docker-fabric/shared-smoke.rfa 16 && /tmp/fabric-run --ram native/docker-fabric/mixed-smoke.rfa 65 && /tmp/fabric-run --ram native/docker-fabric/register-smoke.rfa 4 && /tmp/fabric-run --ram native/docker-fabric/graph-smoke.rfa 4

FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends libstdc++6 && rm -rf /var/lib/apt/lists/*
COPY --from=build /tmp/fabric-run /usr/local/bin/fabric-run
COPY --from=build /tmp/fabric-submit /usr/local/bin/fabric-submit
COPY native/docker-fabric/*.rfa /programs/
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility
USER 65532:65532
ENTRYPOINT ["/usr/local/bin/fabric-run"]
CMD ["/programs/smoke.rfa", "1024"]
