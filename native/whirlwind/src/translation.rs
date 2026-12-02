//! Translation capability of the existing Internal Mesh. Uses the same
//! Iroh transport, device grants and end-to-end desktop HTTPS authentication.
//! Only the fixed translation gateway is reachable; no generic proxy.
use super::*;

const TRANSLATION_ALPN:&[u8]=b"roots/internal/translation/1";
const TRANSLATION_HELLO:&[u8;4]=b"RTT1";
const TRANSLATION_GATEWAY:&str="127.0.0.1:8223";
const SESSION_LIMIT:Duration=Duration::from_secs(900);

async fn endpoint(seed:&[u8;32],server:bool)->Result<Endpoint>{
    let mut b=Endpoint::builder(presets::N0).clear_address_lookup().secret_key(iroh_key(seed));
    if server{b=b.alpns(vec![TRANSLATION_ALPN.to_vec()]);}
    Ok(b.bind().await?)
}

fn translation_allowed(grants:&Path,id:&str)->bool{
    if id.len()!=64||!id.bytes().all(|b|b.is_ascii_hexdigit()){return false}
    let Some(parent)=grants.parent()else{return false};
    let directory=parent.join("translation-devices");
    if directory.join(format!("{id}.deny")).exists(){return false}
    allowed(grants,"iroh",id)||directory.join(format!("{id}.allow")).is_file()
}
async fn host(ep:Endpoint,grants:PathBuf,slots:Arc<Semaphore>,gateway:std::net::SocketAddr){
    while let Some(incoming)=ep.accept().await{
        let Ok(permit)=slots.clone().try_acquire_owned()else{drop(incoming);continue};
        let grants=grants.clone();
        tokio::spawn(async move{
            let _permit=permit;
            let result:Result<()>=async{
                let conn=timeout(SETUP,async{incoming.await}).await??;
                let id=hex::encode(conn.remote_id().as_bytes());
                if !translation_allowed(&grants,&id){conn.close(1u32.into(),b"denied");bail!("not authorized")}
                let (mut send,mut recv)=timeout(SETUP,conn.accept_bi()).await??;
                let mut hello=[0;4];timeout(SETUP,recv.read_exact(&mut hello)).await??;
                if &hello!=TRANSLATION_HELLO||!translation_allowed(&grants,&id){bail!("translation capability denied")}
                let local=timeout(Duration::from_secs(4),TcpStream::connect(gateway)).await??;
                send.write_all(&[OK]).await?;
                // Revoking an existing device terminates its active tunnel,
                // not merely future handshakes. The inner TLS socket closes.
                let revoke=async{
                    loop{tokio::time::sleep(Duration::from_secs(1)).await;
                        if !translation_allowed(&grants,&id){break}}
                };
                tokio::select!{
                    result=bridge_iroh_for(local,send,recv,SESSION_LIMIT)=>result?,
                    _=revoke=>{},
                }
                conn.close(0u32.into(),b"done");Ok(())
            }.await;
            if result.is_err(){eprintln!("Internal translation tunnel rejected or interrupted");}
        });
    }
}
pub async fn serve(seed:&[u8;32],grants:PathBuf,record:PathBuf,seeds:Vec<Multiaddr>)->Result<()>{
    // The normal host uses a separate translation transport seed. It can
    // coexist with the independently running intelligence tunnel.
    let ep=endpoint(seed,true).await?;
    let id=hex::encode(iroh_key(seed).public().as_bytes());
    let emit=async{
        let mut ticks=tokio::time::interval(Duration::from_secs(25));
        ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop{
            ticks.tick().await;
            if timeout(Duration::from_secs(10),ep.online()).await.is_err(){continue}
            let address=ep.addr();
            if let Some(relay)=address.relay_urls().next(){
                // A local owned parent binds this transport address to the
                // existing compute certificate. Never print the pairing key.
                println!("ROOTS_TRANSLATION_ROUTE {id} {relay}");
            };
        }
    };
    let publish=async{
        if seeds.is_empty(){std::future::pending::<Result<()>>().await}
        else{directory::publish_translation_routes(seed,seeds,record).await}
    };
    let slots=Arc::new(Semaphore::new(4));
    tokio::select!{
        _=host(ep.clone(),grants,slots,TRANSLATION_GATEWAY.parse()?)=>bail!("Translation listener stopped"),
        _=emit=>bail!("Translation route monitor stopped"),
        result=publish=>result?,
        result=tokio::signal::ctrl_c()=>result?,
    }
    ep.close().await;Ok(())
}
async fn prepare(seed:&[u8;32],target:&str,relay:&str)->Result<IrohPrepared>{
    let address=EndpointAddr::new(parse_iroh_id(target)?).with_relay_url(relay.parse()?);
    let ep=client_endpoint(seed).await?;
    prepare_address(ep,address).await
}
async fn prepare_address(ep:Arc<Endpoint>,address:EndpointAddr)->Result<IrohPrepared>{
    let conn=ep.connect(address,TRANSLATION_ALPN).await?;
    let (mut send,mut recv)=conn.open_bi().await?;
    send.write_all(TRANSLATION_HELLO).await?;
    let mut ack=[0];recv.read_exact(&mut ack).await?;
    if ack[0]!=OK{bail!("translation tunnel denied")}
    Ok(IrohPrepared{ep,conn,send,recv})
}
pub async fn tunnel(seed:&[u8;32],target:&str,relay:&str)->Result<Tunnel>{
    let path=timeout(SETUP,prepare(seed,target,relay)).await??;
    let listener=TcpListener::bind("127.0.0.1:0").await?;
    let port=listener.local_addr()?.port();
    let task=tokio::spawn(async move{
        if let Ok(Ok((local,_)))=timeout(Duration::from_secs(10),listener.accept()).await{
            drop(listener);
            let _=bridge_iroh_for(local,path.send,path.recv,SESSION_LIMIT).await;
        }
        path.conn.close(0u32.into(),b"done");close_client_endpoint(path.ep).await;
    });
    Ok(Tunnel{port,transport:"iroh",task})
}


#[cfg(test)]
mod tests{
    use super::*;
    #[tokio::test]
    async fn actual_translation_tunnel_and_revocation(){
        use iroh::endpoint::RelayMode;
        let server=Endpoint::builder(presets::N0).relay_mode(RelayMode::Disabled).clear_address_lookup()
            .secret_key(iroh_key(&[41;32])).alpns(vec![TRANSLATION_ALPN.to_vec()]).bind().await.unwrap();
        let client=Arc::new(Endpoint::builder(presets::N0).relay_mode(RelayMode::Disabled).clear_address_lookup()
            .secret_key(iroh_key(&[42;32])).bind().await.unwrap());
        let port=server.bound_sockets().into_iter().find(|a|a.is_ipv4()).unwrap().port();
        let address=EndpointAddr::new(server.id()).with_ip_addr(std::net::SocketAddr::from(([127,0,0,1],port)));
        let tcp=TcpListener::bind("127.0.0.1:0").await.unwrap();
        let gateway=tcp.local_addr().unwrap();
        let root=std::env::temp_dir().join(format!("roots-translation-tunnel-{}-{}",std::process::id(),port));
        std::fs::create_dir_all(&root).unwrap();let grants=root.join("allowed.txt");
        std::fs::write(&grants,"").unwrap();
        let task=tokio::spawn(host(server.clone(),grants.clone(),Arc::new(Semaphore::new(4)),gateway));
        let denied=timeout(Duration::from_secs(10),prepare_address(client.clone(),address.clone())).await.unwrap();
        assert!(denied.is_err());
        std::fs::write(&grants,format!("iroh {}\n",hex::encode(client.id().as_bytes()))).unwrap();
        let mut path=timeout(Duration::from_secs(10),prepare_address(client.clone(),address)).await.unwrap().unwrap();
        let (mut local,_)=timeout(Duration::from_secs(5),tcp.accept()).await.unwrap().unwrap();
        path.send.write_all(b"test-through-actual-iroh").await.unwrap();
        let mut data=[0u8;24];let n=b"test-through-actual-iroh".len();
        timeout(Duration::from_secs(5),local.read_exact(&mut data[..n])).await.unwrap().unwrap();
        assert_eq!(&data[..n],b"test-through-actual-iroh");
        local.write_all(b"answer").await.unwrap();
        let mut answer=[0u8;6];timeout(Duration::from_secs(5),path.recv.read_exact(&mut answer)).await.unwrap().unwrap();
        assert_eq!(&answer,b"answer");
        std::fs::write(&grants,"").unwrap();
        let mut byte=[0u8;1];assert_eq!(timeout(Duration::from_secs(5),local.read(&mut byte)).await.unwrap().unwrap(),0);
        task.abort();client.close().await;server.close().await;std::fs::remove_dir_all(root).unwrap();
    }
}
