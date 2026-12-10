import sapien
from sapien.sensor import (
    StereoDepthSensor,
    StereoDepthSensorConfig
)

from matplotlib import pyplot as plt
from transforms3d.euler import euler2quat
import numpy as np

# 设置金属渲染材质
material = sapien.render.RenderMaterial()
material.base_color = [0.65, 0.65, 0.65, 1.0]
material.metallic = 0.1
material.roughness = 0.35

def load_visual_model(
        scene: sapien.Scene, 
        filename: str, 
        name: str, 
        pose: sapien.Pose
    ):
    entity = sapien.Entity()
    entity.set_name(name)

    render_body = sapien.render.RenderBodyComponent()

    mesh = sapien.render.RenderShapeTriangleMesh(
        filename,
        [0.001, 0.001, 0.001],
        material
    )

    render_body.attach(mesh)
    entity.add_component(render_body)

    entity.set_pose(pose)
    scene.add_entity(entity)

    return entity

def main():

    sapien.render.set_camera_shader_dir("rt")
    sapien.render.set_viewer_shader_dir("rt")

    sapien.render.set_ray_tracing_samples_per_pixel(32)
    sapien.render.set_ray_tracing_path_depth(4)

    scene = sapien.Scene()
    scene.set_timestep(1e-2)
    scene.set_ambient_light([0.5, 0.5, 0.5])
    scene.add_directional_light([0, 1, 0], [0.5, 0.5, 0.5])
    scene.add_ground(altitude = 0)

    bottom_height = 0.1
    hole_height = 0.08 - 0.045
    body_thickness = 0.04
    gasket_thickness = 0.005
    
    hole_pair_gap = 0.2
    hole_gap = 0.1
    hole_pair_offset = 0.05
    num_hole_pair = 3

    load_visual_model(
        scene, "model/body_part.STL", "body", sapien.Pose(
            p = [0.0, 0.0, bottom_height],
            q = euler2quat(-np.pi / 2, np.pi / 2, 0, "syxz") # type: ignore
        )
    )

    for i in range(num_hole_pair):
        load_visual_model(
            scene, "model/gasket.STL", f"gasket_{i}", sapien.Pose(
                p = [ - i * hole_pair_gap - hole_pair_offset, - (body_thickness + gasket_thickness), bottom_height + hole_height],
            )
        )

        load_visual_model(
            scene, "model/nut.STL", f"nut_left_{i}", sapien.Pose(
                p = [ - i * hole_pair_gap - hole_pair_offset, - (body_thickness + gasket_thickness), bottom_height + hole_height],
            )
        )
        load_visual_model(
            scene, "model/nut.STL", f"nut_right_{i}", sapien.Pose(
                p = [ - i * hole_pair_gap - hole_pair_offset - hole_gap, - (body_thickness + gasket_thickness), bottom_height + hole_height],
            )
        )

    mount = sapien.Entity()
    mount.set_name("camera_mount")
    mount.set_pose(
        sapien.Pose(
            p = [-hole_pair_gap - hole_pair_offset, - (body_thickness + gasket_thickness + 0.30), bottom_height + hole_height],
            q = euler2quat(0, 0, np.pi / 2, "sxyz") # type: ignore
        )
    )
    scene.add_entity(mount)

    # 深度传感器配置
    config = StereoDepthSensorConfig()
    config.min_depth = 0.2
    config.max_depth = 2.0
    sensor = StereoDepthSensor(
        config,
        mount,
        sapien.Pose()
    )

    # 创建观察并设置界面
    viewer = scene.create_viewer()
    viewer.set_camera_xyz(x = -4, y = 0, z = 2)
    viewer.set_camera_rpy(r = 0, p = -np.arctan2(2, 4), y = 0)
    assert viewer.window is not None
    viewer.window.set_camera_parameters(near = 0.05, far = 100, fovy = 1)

    scene.step()
    # 仿真循环
    while (not viewer.closed) and (not viewer.window.key_down('q')):
        scene.step()
        scene.update_render()
        viewer.render()

        if viewer.window.key_down('w'):
            # 更新渲染，不执行物理仿真
            scene.update_render()
            # 采集 RGB 和红外图像
            sensor.take_picture()
            # 双目深度计算
            sensor.compute_depth()

            # 获取数据
            rgb = sensor.get_rgb()
            depth = sensor.get_depth()

            fig, axes = plt.subplot_mosaic([[0, 1]])
            axes[0].plot(rgb)
            axes[1].plot(depth)
            plt.savefig(fig, "tmp.png")

if __name__ == "__main__":
    main()