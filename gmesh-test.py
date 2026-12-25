import gmsh

# 1. Инициализация
gmsh.initialize()
gmsh.model.add("ginzburg_landau_quad_mesh")

# 2. Создание или загрузка геометрии 
# (для примера создадим простой квадрат, но здесь может быть gmsh.merge("model.step"))
gmsh.model.occ.addRectangle(0, 0, 0, 1, 1)
gmsh.model.occ.synchronize()

# 3. Генерация начальной треугольной сетки
# Вычисление кросс-поля в Gmsh работает поверх уже существующей треугольной сетки
gmsh.option.setNumber("Mesh.CharacteristicLengthMin", 0.05)
gmsh.option.setNumber("Mesh.CharacteristicLengthMax", 0.05)
gmsh.model.mesh.generate(2)

# 4. Вычисление кросс-поля по методу Гинзбурга-Ландау
# Эта команда найдет сингулярности и подготовит поле для параметризации
gmsh.model.mesh.computeCrossField()

# 5. Выбор алгоритма построения квад-сетки
# Algorithm 11 = Quasi-structured Quad (использует вычисленное кросс-поле)
gmsh.option.setNumber("Mesh.Algorithm", 11)

# (Опционально) Дополнительные настройки качества
gmsh.option.setNumber("Mesh.RecombineAll", 1)
# Можно управлять когерентной длиной (параметр epsilon из статьи), если нужно:
# gmsh.option.setNumber("Mesh.CrossFieldEpsilon", 0.01) 

# 6. Перегенерация сетки. Теперь Gmsh построит квад-сетку, 
# выровненную по сепаратрисам и сингулярностям
gmsh.model.mesh.generate(2)

# 7. Визуализация результата
gmsh.fltk.run()
gmsh.finalize()