# Guion del vídeo: parte de Alonso

Introducción y sistema de seguridad. Unos **3 min 30 s** hablando con calma.
Cada bloque indica la diapositiva que va de fondo y lo que conviene enseñar en pantalla.
El texto está pensado para decirlo en voz alta, así que no hace falta leerlo palabra por palabra.

---

## 1. Portada (diapositiva 1) · 15 s

> Hola, somos Alonso Bernabé y Miguel Sobral, y esto es AirSpell, nuestro proyecto de Visión por Ordenador.
> La idea es bastante sencilla: controlar el ordenador solo con la webcam, sin tocar nada.

**En pantalla:** la portada, o tú delante de la cámara saludando.

## 2. Dos niveles (diapositiva 2) · 25 s

> Lo hemos planteado como si fuera un videojuego con dos niveles.
> En el primero, el de seguridad, escribes una contraseña de cuatro letras en el aire con un rotulador verde.
> Si la secuencia es la buena, se desbloquea el segundo nivel. Ahí la cámara ya no busca colores sino tu cuerpo entero, y con cinco poses de brazos juegas a «Semana de finales».
> Todo está hecho con visión clásica, sin redes neuronales, y funciona en tiempo real.

## 3. El mapa del sistema (diapositiva 3) · 20 s

> Este es el esquema general. Antes de nada se calibra la cámara, una sola vez y offline.
> Luego, en cada fotograma, la imagen se corrige, se pone en espejo para que te veas como en un espejo, y según el estado del decodificador va al nivel de seguridad o al juego.

## 4. Calibración (diapositiva 4) · 25 s

> Para calibrar usamos 15 fotos de un damero de 8 por 6 esquinas.
> OpenCV encuentra las esquinas, las afina a nivel subpíxel y con el método de Zhang saca la matriz de la cámara y los coeficientes de distorsión.
> Nos salió un error de 0,88 píxeles, por debajo del píxel, que para una webcam normal está bastante bien.
> Los mapas de corrección se calculan una vez al arrancar, así que en cada fotograma solo hay que aplicarlos y no perdemos FPS.

*(Si Miguel se encarga de la calibración, sáltate este bloque.)*

## 5. Encontrar el rotulador (diapositiva 5) · 30 s

> Vamos con el nivel de seguridad. Lo primero es encontrar el rotulador en cada fotograma.
> Pasamos la imagen a HSV, porque ahí el color va separado del brillo y el verde se aísla mucho mejor que en RGB.
> Con inRange nos quedamos solo con ese verde. Luego limpiamos el ruido con una erosión y dos dilataciones, y del contorno más grande sacamos el centroide con los momentos.
> Ese punto es la punta de nuestro «boli mágico», y es lo que vamos siguiendo.

**En pantalla:** si puedes, enseña un momento la ventana de la máscara mientras mueves el rotulador.

## 6. Del trazo a la letra (diapositiva 6) · 35 s

> Para escribir, pulso la s para empezar el trazo y la e para terminarlo. Mientras tanto se va guardando la posición del rotulador.
> Para reconocer la letra usamos una versión del reconocedor «dólar uno».
> El trazo se suaviza, se remuestrea a 64 puntos para que no importe lo rápido que escribas, se escala y se centra.
> Después se compara con plantillas que hemos grabado nosotros y gana la más parecida, siempre que la distancia baje de 40.
> Al algoritmo original le quitamos la rotación, porque aquí una L girada ya no es una L.
> Tenemos cinco letras, L, V, Z, C y S, elegidas para que se parezcan poco entre ellas.

## 7. En directo (diapositiva 7 + demo) · 30 s

> Así se ve en directo.
> En azul está la letra que ya he escrito, en verde la que estoy dibujando y el punto rojo es el rotulador.
> Arriba aparecen las letras que llevo y abajo la letra reconocida con su distancia. Aquí la Z sale con 14,5, muy lejos del umbral.
> Y todo va a unos 28 FPS, que es lo que marca el contador de arriba.

**En pantalla:** el trozo del vídeo de la demo en el que escribes las letras (en `Video_visión.mp4`, más o menos del minuto 5:20 al 5:45). El guion pide que el FPS se vea en los fotogramas, y en la demo ya sale arriba a la izquierda.

## 8. El decodificador (diapositiva 8) · 30 s

> Cada letra va al decodificador, que guarda hasta cuatro seguidas.
> Cuando llega la cuarta, las compara en orden con la contraseña. Si coinciden, se abre el segundo nivel. Si no, se borra todo y toca empezar de cero.
> La secuencia también se olvida si un trazo no se reconoce o si pasan 20 segundos sin escribir nada.
> Y con la tecla r se reinicia todo y el sistema se vuelve a bloquear.

## 9. Access granted (diapositiva 9) · 10 s

> Y cuando aciertas la contraseña... acceso concedido.
> A partir de aquí os cuenta Miguel el segundo nivel.

**En pantalla:** el momento de la demo en el que sale UNLOCKED y arranca el juego.

---

## Consejos para grabar

- Graba la voz por bloques: si te trabas, repites solo ese bloque.
- Deja un segundo de silencio al principio y al final de cada bloque, que luego facilita mucho los cortes.
- Pasa las diapositivas en el modo Presentar para que se vean las animaciones.
- Las diapositivas 10 a 15 son de Miguel. En sus notas hay ideas de lo que puede contar.
